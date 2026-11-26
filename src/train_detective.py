"""Target-last GPT-2 classifier ("the Detective", S6E10 1st-place write-up) on GReaT text.

A row is written as the generator wrote it, in a fresh random field order, with the label last:
    ", amount_usd is 61.16, card_type is Visa, ..., is_fraud is True"
and the model predicts the label token. Init: a GReaT replica (distilgpt2 trained on the 20k original rows only, label
anywhere: kernels/replica_llr or the n42 replica). Fine-tuned on a fold's training part with a 2-way loss on the label
token (True vs False), for a FIXED number of epochs: nothing is chosen on the scored fold (the per-epoch probe on held-out
rows is only logged). Score: the True-vs-False log-odds at the label position, one value per random field order.

    python src/train_detective.py --replica <pt> --fold 0 --epochs 2 --K 8 --K-test 4 --out <dir>

--loss any trains the same model with be_great's LM loss on every token instead (label at a random position), and adds
the label-first readout: tf_oof_<f>.npy / tf_test_<f>.npy [rows, K, 2] (log q(fields | label) under False, True).

Outputs in <dir>: oof_<f>.npy [fold rows in train order, K] and test_<f>.npy [test rows, K_test] (log-odds), eval_<f>.json,
det_<f>.pt (the fold model, so a later session can score again). Uses third_party/megayak_lm/lm_member.py for the token
cache (cache_nat.npz) and the GPT-2 module; env LM_HOME holds the cache, DEV=cuda|cpu, BASE=distilgpt2.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--replica", required=True)
ap.add_argument("--fold", required=True, help="0-4")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--K", type=int, default=8, help="field orders per OOF row")
ap.add_argument("--K-test", type=int, default=4, help="field orders per test row")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--eval-n", type=int, default=20000, help="held-out negatives in the logged per-epoch probe (all positives)")
ap.add_argument("--out", required=True)
ap.add_argument("--smoke", type=int, default=0, help="rows per part, for a CPU test")
ap.add_argument("--base", default=os.environ.get("BASE", "distilgpt2"))
ap.add_argument("--init-from", default="", help="weights of a finished run of this fold (det_<f>.pt): train on from "
                "them from epoch --init-epoch + 1 with a fresh optimizer, warmed up again over 100 steps; ignored once "
                "this run has its own det_<f>_state.pt")
ap.add_argument("--init-epoch", type=int, default=0)
ap.add_argument("--deadline", type=float, default=float(os.environ.get("DEADLINE", 0) or 0), help="unix time: stop cleanly")
ap.add_argument("--loss", default="two_way", choices=["two_way", "any"],
                help="two_way: cross-entropy on the label token only, label last (the Detective classifier); any: GReaT LM loss on\n"
                     "every token with the label at a random position (be_great training; the S6E10 winner read this model label-last)")
ap.add_argument("--tf-K", type=int, default=8, help="--loss any: label-first readout, field orders per OOF row")
ap.add_argument("--tf-K-test", type=int, default=4, help="--loss any: label-first readout, field orders per test row")
ap.add_argument("--unlab", type=float, default=0.0,
                help="--loss any: each epoch also trains on this fraction of the unlabeled rows (the held-out fold + test), "
                     "written without the label field; their labels are never read")
ap.add_argument("--score-only", type=int, default=0, help="seed of an extra scoring pass with the saved fold model "
                "det_<f>.pt (no training): writes oof_<f>_s<seed>.npy [K orders] and test_<f>_s<seed>.npy [K-test orders]")
a = ap.parse_args()
os.environ.update(NATURAL="1", BASE=a.base)
sys.path.insert(0, str(ROOT / "third_party/megayak_lm"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import lm_member as L  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

dev, CUDA = L.dev, L.CUDA
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def log(*x):
    print(time.strftime("%m-%d %H:%M:%S"), f"[det f{a.fold}]", *x, flush=True)


g = L.load_data()
R = L.Rows(g)
y = g["y"]
ntr, nte, NC, LMAX = g["ntr"], g["nte"], g["NC"], L.LMAX
labf = torch.as_tensor(g["LABF"], device=dev)                       # ", is_fraud is False|True" token ids (vocab ids)
lab_tok = labf.gather(1, ((labf >= 0).sum(1) - 1)[:, None]).squeeze(1)  # the label word: [id False, id True]
TL = g["T"] + 2


def assemble_last(idx, lab, perm):
    """Fields in `perm` order, then the label segment; returns inputs [B, T] and the position whose output predicts
    the label word (the token before it)."""
    B = idx.numel()
    f = torch.cat([R.t[idx].long(), labf[lab][:, None, :]], 1)              # [B, NC+1, LMAX]
    p = torch.cat([perm, torch.full((B, 1), NC, dtype=perm.dtype, device=dev)], 1)
    seg = f.gather(1, p[:, :, None].expand(-1, -1, LMAX)).reshape(B, -1)
    valid = seg >= 0
    n_tok = valid.sum(1)
    T = int(n_tok.max())
    pos = torch.where(valid, valid.cumsum(1) - 1, torch.full_like(seg, T))
    buf = torch.full((B, T + 1), g["PAD"], dtype=torch.long, device=dev)
    buf.scatter_(1, pos, seg.clamp_min(0))
    return buf[:, :T], n_tok - 2                                            # label word at n_tok-1, predicted at n_tok-2


def logodds(m, idx, perm):
    inp, at = assemble_last(idx, torch.zeros(idx.numel(), dtype=torch.long, device=dev), perm)
    with torch.autocast(dev, dtype=L.AMP, enabled=CUDA):
        h = m.hidden(inp)
    hl = h[torch.arange(idx.numel(), device=dev), at].float()
    w = m.wte.weight[lab_tok].float()                                     # [2, d]
    z = hl @ w.T                                                          # [B, 2]: False, True
    return z[:, 1] - z[:, 0]


@torch.no_grad()
def score(m, rows, K, seed, bs=256):
    m.eval()
    res = np.zeros((len(rows), K), np.float32)
    srt = np.argsort(R.lens[rows], kind="stable")
    rt = torch.as_tensor(rows[srt], device=dev)
    gen = torch.Generator(device=dev)
    for k in range(K):
        gen.manual_seed(seed * 1000 + 500 + k)
        o = torch.empty(len(rows), device=dev)
        for s in range(0, len(rows), bs):
            idx = rt[s:s + bs]
            o[s:s + idx.numel()] = logodds(m, idx, R.perm(idx.numel(), gen))
        res[srt, k] = o.float().cpu().numpy()
    m.train()
    return res


folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(ntr), y[:ntr]))
f = int(a.fold)
tr, va = folds[f]
fo = np.loadtxt(ROOT / "data/folds.csv", delimiter=",", skiprows=1, dtype=np.int64) if (ROOT / "data/folds.csv").exists() else None
if fo is not None:
    assert np.array_equal(np.flatnonzero(fo[:, 1] == f), va), "fold rows differ from data/folds.csv"
te = np.arange(ntr, ntr + nte)
rs = np.random.RandomState(a.seed + f)
ev = np.r_[va[y[va] == 1], rs.choice(va[y[va] == 0], min(a.eval_n, int((y[va] == 0).sum())), replace=False)]
if a.smoke:
    tr, va, te = rs.choice(tr, a.smoke, replace=False), np.r_[va[y[va] == 1][:a.smoke // 4], va[y[va] == 0][:a.smoke]], te[:a.smoke]
    ev = va
unl = np.r_[va, te]                                                     # --unlab: rows whose label is never read
n_u = int(round(a.unlab * len(unl))) if a.loss == "any" else 0
islab = torch.zeros(ntr + nte, dtype=torch.bool, device=dev)
islab[torch.as_tensor(tr, device=dev)] = True
if n_u:
    log(f"semi-supervised: {n_u} of {len(unl)} unlabeled rows (held-out fold + test, no label field) join each epoch")
m = L.load_lm(g, a.replica)
ck = out / f"det_{f}.pt"
if a.score_only:                                                        # extra field orders from the saved fold model
    assert a.score_only not in (a.seed, a.seed - 7) and a.score_only != a.seed + 7, "these orders were already scored"
    m.load_state_dict(torch.load(ck, map_location=dev, weights_only=True))
    tag = f"_s{a.score_only}"
    t0 = time.time()
    if not (out / f"oof_{f}{tag}.npy").exists():
        o = score(m, va, a.K, a.score_only)
        np.save(out / f"oof_{f}{tag}.npy", o)
        log(f"extra OOF orders (seed {a.score_only}): AUC {roc_auc_score(y[va], o.mean(1)):.5f} (K {a.K}), {(time.time() - t0) / 60:.1f} min")
    if a.K_test and not (out / f"test_{f}{tag}.npy").exists():
        np.save(out / f"test_{f}{tag}.npy", score(m, te, a.K_test, a.score_only + 7))
        log(f"extra test orders (seed {a.score_only}, K {a.K_test}), {(time.time() - t0) / 60:.1f} min")
    log("done")
    sys.exit(0)
state = out / f"det_{f}_state.pt"
ydev = torch.as_tensor(np.maximum(y, 0), device=dev)
start_ep = 0
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.0, fused=CUDA)
scaler = torch.amp.GradScaler("cuda", enabled=CUDA and L.AMP == torch.float16)
if state.exists():
    st = torch.load(state, map_location=dev, weights_only=True)
    m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
    start_ep = int(st["epoch"]) + 1
    log(f"resumed after epoch {start_ep}")
elif a.init_from:
    m.load_state_dict(torch.load(a.init_from, map_location=dev, weights_only=True))
    start_ep = a.init_epoch
    log(f"init from {a.init_from}: trains on from epoch {start_ep + 1} of {a.epochs}, fresh optimizer")
per = (len(tr) + n_u) // a.bs
total = per * a.epochs
warm0 = a.init_epoch * per if a.init_from else 0                      # warmup restarts where --init-from takes over
curve = json.loads((out / f"eval_{f}.json").read_text()) if (out / f"eval_{f}.json").exists() else {}
torch.manual_seed(a.seed * 1000 + f)
m.train()
t0 = time.time()
for ep in range(start_ep, a.epochs):
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed * 1000 + 10 * f + ep)
    rows_ep = tr if not n_u else np.r_[tr, np.random.RandomState((a.seed * 1000 + 10 * f + ep + 500) % 2**31).choice(
        unl, n_u, replace=False)]
    bt, tbl = R.batches(rows_ep, a.bs, np.random.RandomState((a.seed * 1000 + 10 * f + ep) % 2**31))
    run, seen = 0.0, 0
    for s in range(per):
        step = ep * per + s
        for grp in opt.param_groups:
            grp["lr"] = a.lr * min(1.0, (step - warm0 + 1) / 100) * max(0.0, 1 - step / total)
        idx = bt[s]
        lab = ydev[idx]
        if a.loss == "any":                                             # be_great: every field + the label, fresh order
            inp, tgt = R.assemble_any(idx, lab, gen, tbl[s] + 2, labeled=islab[idx] if n_u else None)
            with torch.autocast(dev, dtype=L.AMP, enabled=CUDA):
                lg = m(inp)
            loss = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        else:
            inp, at = assemble_last(idx, lab, R.perm(idx.numel(), gen))
            with torch.autocast(dev, dtype=L.AMP, enabled=CUDA):
                h = m.hidden(inp)
            hl = h[torch.arange(idx.numel(), device=dev), at].float()
            z = hl @ m.wte.weight[lab_tok].float().T
            loss = F.cross_entropy(z, lab)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        run += float(loss.detach()) if (s + 1) % 200 == 0 else 0.0
        seen += idx.numel()
        if (s + 1) % 2000 == 0:
            log(f"ep {ep + 1}/{a.epochs} step {s + 1}/{per} loss {run / 10:.4f} {seen / (time.time() - t0):.0f} rows/s")
            run = 0.0
        if a.deadline and (s + 1) % 50 == 0 and time.time() > a.deadline:
            log("deadline inside an epoch: the epoch restarts in the next session")
            sys.exit(75)
    torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": ep}, state)
    e = score(m, ev, 2, a.seed)
    curve[str(ep + 1)] = float(roc_auc_score(y[ev], e.mean(1)))
    (out / f"eval_{f}.json").write_text(json.dumps(curve))
    log(f"epoch {ep + 1}/{a.epochs} done, {(time.time() - t0) / 60:.1f} min; held-out probe (logged only) AUC {curve[str(ep + 1)]:.5f}")
torch.save(m.state_dict(), ck)
if not (out / f"oof_{f}.npy").exists():
    o = score(m, va, a.K, a.seed)
    np.save(out / f"oof_{f}.npy", o)
    log(f"OOF fold {f}: AUC {roc_auc_score(y[va], o.mean(1)):.5f} (K {a.K}), {(time.time() - t0) / 60:.1f} min")
if not (out / f"test_{f}.npy").exists():
    np.save(out / f"test_{f}.npy", score(m, te, a.K_test, a.seed + 7))
    log(f"test scored (K {a.K_test}), {(time.time() - t0) / 60:.1f} min")
if a.loss == "any":                                                 # the same model read label first (Bayes)
    if not (out / f"tf_oof_{f}.npy").exists():
        ll = L.score(m, R, va, a.tf_K, a.seed + 100 + f)
        np.save(out / f"tf_oof_{f}.npy", ll)
        log(f"label-first readout fold {f}: AUC {roc_auc_score(y[va], L.bayes(ll, 0.5)):.5f} (K {a.tf_K}), "  # AUC: no prior needed
            f"{(time.time() - t0) / 60:.1f} min")
    if not (out / f"tf_test_{f}.npy").exists():
        np.save(out / f"tf_test_{f}.npy", L.score(m, R, te, a.tf_K_test, a.seed + 200 + f))
        log(f"label-first test scored (K {a.tf_K_test}), {(time.time() - t0) / 60:.1f} min")
if state.exists():
    state.unlink()
log("done")
