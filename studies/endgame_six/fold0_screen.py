"""Fold-0 screen of candidate members against 0109 (the proof-of-concept gate of studies/endgame_six/README.md).

    python studies/endgame_six/fold0_screen.py name=path [name=path ...] [--ref name] [--halves 10]
    python studies/endgame_six/fold0_screen.py both=a.npy+b.npy --fold 2    # two columns added as one candidate

A candidate is a .npy with one value per train row (NaN outside fold 0 is fine) or a .npz with `idx` + `oof`
(several .npz joined with commas are averaged as logits per row, e.g. 4 seeds). On the fold-0 rows: 0109's pool
(0023's 108 members + 0106-0108, logit-rank, z-scored over the fold-0 rows) with and without the candidate, 0052's
C-bag (exact Newton, C in 0023's grid) cross-fitted over --halves random halves (fit on one half, score the other),
paired DeLong per repeat. Gate: gain > 0 and z >= 1.
"""
import argparse, os, sys

import numpy as np
from scipy.special import logit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "studies/stack_strategies"))
sys.path.insert(0, os.path.join(ROOT, "studies/lm_generator"))
from probe_member import cbag, paired, logit_rank  # noqa: E402

U = 1e5
NN = ["0106_pub-megayak-realmlp8", "0107_pub-yekenot-realmlp-ptk", "0108_pub-yekenot-tabm-ptk"]


def load_cand(spec, n, rows):
    """values on `rows` (fold-0 rows, train order)"""
    v = np.full(n, np.nan)
    parts = spec.split(",")
    if parts[0].endswith(".npz"):
        acc = np.zeros(n); cnt = np.zeros(n)
        for p in parts:
            with np.load(p) as z:
                o = z["oof"].astype(np.float64)
                prob = o.min() >= 0 and o.max() <= 1          # probabilities: average as logits; scores: as is
                acc[z["idx"]] += logit(np.clip(o, 1e-7, 1 - 1e-7)) if prob else o
                cnt[z["idx"]] += 1
        ok = cnt > 0
        v[ok] = acc[ok] / cnt[ok]
    else:
        v = np.load(parts[0]).astype(np.float64).ravel()
        assert v.shape == (n,), (spec, v.shape)
    out = v[rows]
    assert np.isfinite(out).all(), f"{spec}: {np.isnan(out).sum()} fold-0 rows missing"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cands", nargs="+", help="name=path")
    ap.add_argument("--ref", default=None, help="also report each candidate's gain minus this candidate's")
    ap.add_argument("--halves", type=int, default=10)
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
    y, folds = z["y"].astype(int), z["folds"]
    rows = np.flatnonzero(folds == a.fold)
    Xo = z["Xo"].astype(np.float64)
    cols = [Xo[rows]]
    for mid in NN:                                   # 0109's pool = 0023's 108 + the 3 NN members
        o = np.load(os.path.join(ROOT, "artifacts", mid, "oof.npy")).astype(np.float64)
        cols.append(logit_rank(o)[rows][:, None])
    del Xo
    base = np.hstack(cols)
    names = [str(s) for s in z["names"]] + NN
    yr = y[rows]
    cands = {}
    zb = (base - base.mean(0)) / base.std(0)
    A = np.column_stack([np.ones(len(yr)), zb])
    for c in a.cands:
        nm, spec = c.split("=", 1)
        zcs = []
        for part in spec.split("+"):                 # "a.npy+b.npy": one candidate of several columns, added together
            v = load_cand(part, len(y), rows)
            zc = logit_rank(v)
            zz = (zc - zc.mean()) / zc.std()
            cor = zb.T @ zz / len(zz)
            k = int(np.argmax(cor))
            r = zz - A @ np.linalg.lstsq(A, zz, rcond=None)[0]
            tag = nm if "+" not in spec else f"{nm}[{os.path.basename(part)}]"
            print(f"{tag:24s} fold-{a.fold} AUC {roc_auc_score(yr, v):.5f} | closest pool member {names[k]} rho {cor[k]:.4f} "
                  f"| unique share {r.var():.4f}", flush=True)
            zcs.append(zc)
        cands[nm] = np.column_stack(zcs)
    configs = {"base": base}
    for nm, zc in cands.items():
        configs[nm] = np.column_stack([base, zc])
    Z = {k: (v - v.mean(0)) / v.std(0) for k, v in configs.items()}
    rng = np.random.default_rng(0)
    res = {k: [] for k in Z}
    for rep in range(a.halves):
        h = rng.random(len(yr)) < 0.5
        for k, X in Z.items():
            s = np.zeros(len(yr))
            for part in (h, ~h):
                s[part] = cbag(X[~part], yr[~part], X[part])
            res[k].append(s)
    print(f"fold {a.fold}, {a.halves} random halves; base AUC {np.mean([roc_auc_score(yr, s) for s in res['base']]):.6f}")
    out = {}
    for nm in cands:
        ds, ses = zip(*[paired(yr, s, b) for s, b in zip(res[nm], res["base"])])
        d, se = float(np.mean(ds)), float(np.mean(ses))
        up = sum(x > 0 for x in ds)
        gate = "PASS" if d > 0 and d / se >= 1 else "fail"
        out[nm] = (d, se)
        print(f"  + {nm:22s} gain {d * U:+6.2f} +/- {se * U:4.2f}u (z {d / se:+.2f}, P(gain>0) {norm.cdf(d / se):.2f}, "
              f"{up}/{a.halves} halves up)  gate: {gate}", flush=True)
    if a.ref and a.ref in cands:
        for nm in cands:
            if nm == a.ref:
                continue
            ds, ses = zip(*[paired(yr, s, b) for s, b in zip(res[nm], res[a.ref])])
            print(f"  {nm} vs {a.ref}: {np.mean(ds) * U:+6.2f} +/- {np.mean(ses) * U:4.2f}u "
                  f"({sum(x > 0 for x in ds)}/{a.halves} halves up)")


if __name__ == "__main__":
    main()
