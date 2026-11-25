"""Score rows under a GReaT-style replica (distilgpt2, natural text, trained only on the 20k original rows).

The replica never saw a synthetic label, so its score on a train row is honest without folds. For each row and K
random column orders, it computes log q(fields | "is_fraud is <label>") under both labels, at several sampling
temperatures (the generator sampled at T ~ 0.7, studies/deep_mining) and with top-k truncation (HF's default top_k=50).

    python src/score_replica.py --ckpt <replica .pt> --rows fold0 --neg 20000 --K 4 --out <file.npz>
    python src/score_replica.py ... --rows all          # every train + test row (GPU)

Output npz: idx (row index in the cache: train rows first, then test), y, and for each variant v an array ll_<v> of
shape [n, K, 2] (log-likelihood under False, True), plus oot_<v> (tokens outside the top-k, per label). With
--per-field, pf_t<T> [n, 2, NC]: each column's share of the log-likelihood (its ", col is value" tokens), summed over
the K_done orders.
"""
import argparse, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--home", default=str(ROOT / "work/replica_llr/lmhome"), help="LM_HOME: holds cache_nat.npz")
ap.add_argument("--rows", default="fold0", help="fold0 | fold<k> | all | train | test")
ap.add_argument("--neg", type=int, default=20000, help="negatives sampled from the fold (all positives kept); 0 = all")
ap.add_argument("--K", type=int, default=4)
ap.add_argument("--temps", default="1.0,0.7")
ap.add_argument("--topk", type=int, default=50)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--dev", default=os.environ.get("DEV", "cpu"),
                help="torch device (default: $DEV, else cpu; a kernel that leaves it out on a GPU box scores on the CPU)")
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0, help="score only the first N selected rows (speed test)")
ap.add_argument("--shard", default="0/1", help="i/n: score the i-th of n contiguous slices of the selected rows")
ap.add_argument("--base", default="distilgpt2", help="model size of the checkpoint (tiny for smoke tests)")
ap.add_argument("--per-field", action="store_true",
                help="also save pf_<t>: per-field log-likelihood sums [n, 2, NC] (summed over the K_done orders) for "
                     "each temperature; tokens outside every field (END) are left out")
a = ap.parse_args()

os.environ.update(NATURAL="1", BASE=a.base, DEV=a.dev, LM_HOME=a.home, TAG="probe")
sys.path.insert(0, str(ROOT / "third_party/megayak_lm"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import lm_member as L  # noqa: E402

torch.set_num_threads(a.threads)
g = L.load_data()
ntr, nte = g["ntr"], g["nte"]
y_all = g["y"]
if a.rows.startswith("fold"):
    k = int(a.rows[4:])
    folds = np.loadtxt(ROOT / "data/folds.csv", delimiter=",", skiprows=1, dtype=np.int64)
    assert (folds[:, 0] == np.arange(ntr)).all()
    fr = np.flatnonzero(folds[:, 1] == k)
    pos, neg = fr[y_all[fr] == 1], fr[y_all[fr] == 0]
    if a.neg:
        neg = np.sort(np.random.default_rng(a.seed).choice(neg, a.neg, replace=False))
    rows = np.sort(np.r_[pos, neg])
elif a.rows == "all":
    rows = np.arange(ntr + nte)
elif a.rows == "train":
    rows = np.arange(ntr)
elif a.rows == "test":
    rows = np.arange(ntr, ntr + nte)
else:
    raise SystemExit(a.rows)
if a.limit:
    rows = rows[:a.limit]
si, sn = map(int, a.shard.split("/"))
rows = np.array_split(rows, sn)[si]
print(f"rows {len(rows)} (pos {(y_all[rows] == 1).sum()}), K {a.K}, temps {a.temps}, topk {a.topk}", flush=True)

R = L.Rows(g)
m = L.load_lm(g, a.ckpt)
m.eval()
# structural tokens of a field ", col is value": the column name and " is". GReaT's generator picks the field order
# itself, so these tokens score the order choice; the "v" variants drop them (a uniform order prior) and keep the
# value tokens, the "," that ends a value and END.
NC, LMAX = g["NC"], L.LMAX
name_mask = np.zeros((NC, LMAX), bool)
for j in range(NC):
    nl = int((g["colids"][j] >= 0).sum())
    ids = np.searchsorted(g["vocab"], g["colids"][j][:nl])
    seg0 = g["toks"][0, j]
    assert np.array_equal(seg0[1:1 + nl], ids), (j, seg0[:nl + 2], ids)
    name_mask[j, 1:2 + nl] = True                    # name tokens + " is"
name_mask_t = torch.as_tensor(name_mask, device=L.dev)
temps = [float(t) for t in a.temps.split(",")]
variants = [f"t{t:g}" for t in temps] + [f"t{t:g}v" for t in temps] + [f"t{t:g}k{a.topk}" for t in temps if a.topk]
res = {v: np.zeros((len(rows), a.K, 2), np.float32) for v in variants}
oot = {f"t{t:g}k{a.topk}": np.zeros((len(rows), a.K, 2), np.int16) for t in temps if a.topk}
pf = {f"t{t:g}": np.zeros((len(rows), 2, NC), np.float32) for t in temps} if a.per_field else {}
srt = np.argsort(R.lens[rows], kind="stable")
ls = R.lens[rows][srt]
rows_t = torch.as_tensor(rows[srt], device=L.dev)
gen = torch.Generator(device=L.dev)
FLOOR = -30.0
t0 = time.time()
with torch.inference_mode():
    for kk in range(a.K):
        gen.manual_seed(a.seed * 1000 + kk)
        tk = time.time()
        for s in range(0, len(rows), a.bs):
            idx = rows_t[s:s + a.bs]
            n = idx.numel()
            perm = R.perm(n, gen)
            Tn = int(ls[s + n - 1])
            inp, tgt = R.assemble(idx, torch.zeros(n, dtype=torch.long, device=L.dev), perm, Tn)
            seg = R.t[idx].long().gather(1, perm[:, :, None].expand(-1, -1, LMAX)).reshape(n, -1)
            valid = seg >= 0
            pos = torch.where(valid, valid.cumsum(1) + R.P, torch.full_like(seg, Tn + 1))
            sm = name_mask_t[perm].reshape(n, -1) & valid
            mbuf = torch.zeros((n, Tn + 2), dtype=torch.bool, device=L.dev)
            mbuf.scatter_(1, pos, sm)
            struct = mbuf[:, 1:Tn + 1].repeat(2, 1)                 # target t is token t+1
            if a.per_field:                                         # column id of each target token; NC = no field
                fidx = perm[:, :, None].expand(-1, -1, LMAX).reshape(n, -1)
                fbuf = torch.full((n, Tn + 2), NC, dtype=torch.long, device=L.dev)
                fbuf.scatter_(1, pos, torch.where(valid, fidx, torch.full_like(fidx, NC)))
                fid = fbuf[:, 1:Tn + 1].repeat(2, 1)
            both = torch.cat([inp, inp])
            both[n:, R.P] = R.labid[1]
            with torch.autocast("cuda", dtype=torch.float16, enabled=L.CUDA):
                lg = m(both).float()                               # [2n, L, V+1]; the LM head runs in fp32
            t2 = tgt.repeat(2, 1)
            mask = t2 != -100
            tg = t2.clamp_min(0)[..., None]
            if a.topk:
                kth = lg.topk(a.topk, -1).values[..., -1:]
                tl = lg.gather(-1, tg)
                inside = (tl >= kth).squeeze(-1)
            for t in temps:
                z = lg / t
                lp = z.gather(-1, tg).squeeze(-1) - torch.logsumexp(z, -1)
                v = (lp * mask).sum(1)
                res[f"t{t:g}"][srt[s:s + n], kk, 0] = v[:n].cpu().numpy()
                res[f"t{t:g}"][srt[s:s + n], kk, 1] = v[n:].cpu().numpy()
                if a.per_field:
                    pfs = torch.zeros((2 * n, NC + 1), device=L.dev).scatter_add_(1, fid, lp * mask)[:, :NC]
                    pf[f"t{t:g}"][srt[s:s + n], 0] += pfs[:n].cpu().numpy()
                    pf[f"t{t:g}"][srt[s:s + n], 1] += pfs[n:].cpu().numpy()
                vv = (lp * (mask & ~struct)).sum(1)
                res[f"t{t:g}v"][srt[s:s + n], kk, 0] = vv[:n].cpu().numpy()
                res[f"t{t:g}v"][srt[s:s + n], kk, 1] = vv[n:].cpu().numpy()
                if a.topk:
                    zt = torch.where(lg >= kth, z, torch.full_like(z, -1e9))
                    lpt = zt.gather(-1, tg).squeeze(-1) - torch.logsumexp(zt, -1)
                    lpt = torch.where(inside, lpt, torch.full_like(lpt, FLOOR))
                    vt = (lpt * mask).sum(1)
                    no = ((~inside) & mask).sum(1)
                    key = f"t{t:g}k{a.topk}"
                    res[key][srt[s:s + n], kk, 0] = vt[:n].cpu().numpy()
                    res[key][srt[s:s + n], kk, 1] = vt[n:].cpu().numpy()
                    oot[key][srt[s:s + n], kk, 0] = no[:n].cpu().numpy()
                    oot[key][srt[s:s + n], kk, 1] = no[n:].cpu().numpy()
            if s == 0 and kk == 0:
                print(f"first batch {time.time() - t0:.1f}s", flush=True)
            if (s // a.bs) % 50 == 0 and s:
                el = time.time() - tk
                print(f"order {kk + 1}/{a.K}: {s + n}/{len(rows)} rows, {(s + n) / el:.1f} rows/s", flush=True)
        print(f"order {kk + 1}/{a.K} done in {(time.time() - tk) / 60:.1f} min", flush=True)
        tmp = a.out[:-4] + ".tmp.npz" if a.out.endswith(".npz") else a.out + ".tmp.npz"
        np.savez(tmp, idx=rows, y=y_all[rows], K_done=kk + 1, **{f"ll_{k}": v for k, v in res.items()},
                 **{f"oot_{k}": v for k, v in oot.items()}, **{f"pf_{k}": v for k, v in pf.items()})
        os.replace(tmp, a.out if a.out.endswith(".npz") else a.out + ".npz")  # a kill at the session cap keeps the last order
print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}", flush=True)
