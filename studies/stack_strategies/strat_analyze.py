"""Analyse the stacking-strategy OOFs (work/dm/strat/<pool>_<s>.npz) against the logged reference (0023 / 0034) and
against `base` (the 0023 recipe solved exactly).

  * d       : fold-mean AUC difference (each fold's AUC from its own stacker fit, as kgkit compares)
  * t5      : paired t over the 5 fold differences (4 df)
  * se      : paired DeLong SE of d, computed inside each fold and combined (var/25)
  * P(priv) : chance the private split (240k rows) shows a gain, for a true gain estimated as d with SE se:
              Phi(d / sqrt(se^2 + se_240^2)), se_240 = se * sqrt(700k/240k) (private sampling noise)
  * selection-aware: for each fold k pick the strategy with the best mean d on the other four folds and score it on
    fold k; the mean is what "take the best-looking strategy" is worth (winner's curse removed)
  * meta-averages fixed before any result (per-fold z-scored OOFs, no fitting, so still nested):
      M1_views = base + raw + gauss + two_views, M2_metas = base + lda + ridge, M3_all = every strategy run
"""
import glob, os, sys
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = "/home/nammovuivui/playground-series-s6e11"
z = np.load(f"{ROOT}/work/dm/stack0023_cache.npz"); y, folds = z["y"].astype(int), z["folds"]
REF = {"full": "0023_stack-pub-all-q17-nosameer", "nowide": "0034_stack-0023-nowide"}
N_PRIV = 240_000


def delong_parts(yk, s):
    pos, neg = s[yk == 1], s[yk == 0]
    sn, sp = np.sort(neg), np.sort(pos)
    v10 = (np.searchsorted(sn, pos, "left") + np.searchsorted(sn, pos, "right")) / (2 * len(neg))
    v01 = 1 - (np.searchsorted(sp, neg, "left") + np.searchsorted(sp, neg, "right")) / (2 * len(pos))
    return v10.mean(), v10, v01


def paired(a, b):
    """fold AUCs of a and b, fold differences, DeLong SE of the fold-mean difference."""
    d, var = [], 0.0
    for k in range(5):
        m = folds == k; yk = y[m]
        A, a10, a01 = delong_parts(yk, a[m]); B, b10, b01 = delong_parts(yk, b[m])
        d.append(A - B)
        var += np.var(a10 - b10, ddof=1) / len(a10) + np.var(a01 - b01, ddof=1) / len(a01)
    return np.array(d), np.sqrt(var) / 5


def zfold(p):
    q = p.astype(np.float64).copy()
    for k in range(5):
        m = folds == k; q[m] = (q[m] - q[m].mean()) / q[m].std()
    return q


def row(name, p, ref):
    d, se = paired(p, ref)
    t5 = d.mean() / (d.std(ddof=1) / np.sqrt(5) + 1e-15)
    se_priv = se * np.sqrt(len(y) / N_PRIV)
    pp = norm.cdf(d.mean() / np.sqrt(se ** 2 + se_priv ** 2))
    return d, t5, se, pp


def main(pools=("full", "nowide")):
    for pool in pools:
        files = sorted(glob.glob(f"{ROOT}/work/dm/strat/{pool}_*.npz"))
        if not files: continue
        S = {os.path.basename(f)[len(pool) + 1:-4]: np.load(f)["oof"] for f in files}
        pre = {"M1_views": ["base", "raw", "gauss", "two_views"], "M2_metas": ["base", "lda", "ridge"],
               "M3_all": [s for s in S]}
        for m, mem in pre.items():
            if all(s in S for s in mem): S[m] = np.mean([zfold(S[s]) for s in mem], 0)
        logged = np.load(f"{ROOT}/artifacts/{REF[pool]}/oof.npy")
        refs = [(REF[pool][:4], logged)] + ([("base", S["base"])] if "base" in S else [])
        for lab, ref in refs:
            rows = []
            for s, p in S.items():
                if lab == "base" and s == "base": continue
                rows.append((s,) + row(s, p, ref))
            rows.sort(key=lambda r: -r[1].mean())
            print(f"\n=== pool {pool}: vs {lab}  (1u = 1e-5 AUC)")
            print(f"{'strategy':15s} {'d':>7s} {'se':>5s} {'t5':>6s} {'up':>4s}   per-fold d                          P(priv>0)")
            for s, d, t5, se, pp in rows:
                print(f"{s:15s} {d.mean()*1e5:+6.2f}u {se*1e5:4.2f} {t5:+6.2f} {int((d > 0).sum()):2d}/5   "
                      + " ".join(f"{x*1e5:+6.2f}" for x in d) + f"   {pp:.2f}")
            singles = [r for r in rows if not r[0].startswith("M")]
            if len(singles) > 1:
                sel = []
                for k in range(5):
                    o = [j for j in range(5) if j != k]
                    best = max(singles, key=lambda r: r[1][o].mean()); sel.append((k, best[0], best[1][k]))
                print("selection-aware (best on 4 folds, scored on the 5th): "
                      + ", ".join(f"f{k} {s} {v*1e5:+.2f}u" for k, s, v in sel)
                      + f" -> mean {np.mean([v for _, _, v in sel])*1e5:+.2f}u")


if __name__ == "__main__":
    main(sys.argv[1:] or ("full", "nowide"))
