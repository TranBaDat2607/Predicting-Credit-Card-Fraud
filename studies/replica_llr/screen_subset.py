"""Fold-k screen of replica LLR columns against 0109, on the subset of fold-k rows the replica scored.

Same recipe as studies/endgame_six/fold0_screen.py (0109's pool: 0023's 108 members + 0106-0108, logit-rank, z-scored;
0052's C-bag cross-fitted over random halves; paired DeLong), restricted to the rows in the scorer's npz (all
positives of the fold + a random sample of its negatives: AUC is unbiased under negative subsampling).

    python studies/replica_llr/screen_subset.py work/replica_llr/<scores>.npz [--halves 10]
"""
import argparse, os, sys

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "studies/stack_strategies"))
sys.path.insert(0, os.path.join(ROOT, "studies/lm_generator"))
from probe_member import cbag, paired, logit_rank  # noqa: E402

U = 1e5
NN = ["0106_pub-megayak-realmlp8", "0107_pub-yekenot-realmlp-ptk", "0108_pub-yekenot-tabm-ptk"]
ap = argparse.ArgumentParser()
ap.add_argument("scores")
ap.add_argument("--halves", type=int, default=10)
ap.add_argument("--variants", default="", help="comma list of ll_ keys (default: all)")
a = ap.parse_args()

s = np.load(a.scores)
idx, ys = s["idx"], s["y"].astype(int)
Kd = int(s["K_done"])
z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
y, folds = z["y"].astype(int), z["folds"]
assert (y[idx] == ys).all()
fk = np.unique(folds[idx])
assert len(fk) == 1, fk
fold_rows = np.flatnonzero(folds == fk[0])
Xo = z["Xo"].astype(np.float64)
cols = [Xo[idx]]
for mid in NN:
    o = np.load(os.path.join(ROOT, "artifacts", mid, "oof.npy")).astype(np.float64)
    cols.append(logit_rank(o)[idx][:, None])       # over all train rows, as fold0_screen.py does
base = np.hstack(cols)
names = [str(n) for n in z["names"]] + NN
yr = y[idx]
print(f"fold {fk[0]}: {len(idx)} rows ({yr.sum()} pos), K {Kd} orders scored")
ref_ids = {"0109": "0109_stack-0052-nn3", "0135": "0135_stack-0109-story2"}
for nm, mid in ref_ids.items():
    p = os.path.join(ROOT, "artifacts", mid, "oof.npy")
    if os.path.exists(p):
        print(f"  {nm} OOF AUC on these rows {roc_auc_score(yr, np.load(p)[idx]):.5f}")

keys = [k for k in s.files if k.startswith("ll_")] if not a.variants else ["ll_" + v for v in a.variants.split(",")]
cands = {}
zb = (base - base.mean(0)) / base.std(0)
for k in keys:
    ll = s[k][:, :Kd].astype(np.float64)
    for agg in ("lse", "mean"):
        if agg == "lse":
            v = logsumexp(ll[:, :, 1], 1) - logsumexp(ll[:, :, 0], 1)
        else:
            v = (ll[:, :, 1] - ll[:, :, 0]).mean(1)
        nm = f"{k[3:]}_{agg}"
        zc = logit_rank(v)
        zz = (zc - zc.mean()) / zc.std()
        cor = zb.T @ zz / len(zz)
        j = int(np.argmax(cor))
        A = np.column_stack([np.ones(len(zz)), zb])
        r = zz - A @ np.linalg.lstsq(A, zz, rcond=None)[0]
        print(f"{nm:14s} AUC {roc_auc_score(yr, v):.5f} | closest {names[j]} rho {cor[j]:.4f} | unique share {r.var():.4f}",
              flush=True)
        cands[nm] = zc
configs = {"base": base, **{nm: np.column_stack([base, zc]) for nm, zc in cands.items()}}
Z = {k: (v - v.mean(0)) / v.std(0) for k, v in configs.items()}
rng = np.random.default_rng(0)
res = {k: [] for k in Z}
for rep in range(a.halves):
    h = rng.random(len(yr)) < 0.5
    for k, X in Z.items():
        sc = np.zeros(len(yr))
        for part in (h, ~h):
            sc[part] = cbag(X[~part], yr[~part], X[part])
        res[k].append(sc)
print(f"{a.halves} random halves; base AUC {np.mean([roc_auc_score(yr, q) for q in res['base']]):.6f}")
for nm in cands:
    ds, ses = zip(*[paired(yr, q, b) for q, b in zip(res[nm], res["base"])])
    d, se = float(np.mean(ds)), float(np.mean(ses))
    up = sum(x > 0 for x in ds)
    gate = "PASS" if d > 0 and d / se >= 1 else "fail"
    print(f"  + {nm:14s} gain {d * U:+6.2f} +/- {se * U:4.2f}u (z {d / se:+.2f}, P(gain>0) {norm.cdf(d / se):.2f}, "
          f"{up}/{a.halves} halves up)  gate: {gate}", flush=True)
