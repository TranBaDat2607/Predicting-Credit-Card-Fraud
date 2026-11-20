"""Are the full-pool strategy gains anything more than 'more weight on goodpjw2008's wide_lm stack'?

For each strategy s and fold k (margins z-scored within the fold): beta_k = <s - b, w - b> / <w - b, w - b>, the share of
the way s moved from the exact base stack b toward wide_lm w. The fixed mix m_beta = (1 - beta) b + beta w moves the
same distance with no fitting. residual = gain(s) - gain(m_beta): what the strategy adds beyond 'more wide_lm'.
"""
import glob, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = "/home/nammovuivui/playground-series-s6e11"
z = np.load(f"{ROOT}/work/dm/stack0023_cache.npz"); y, folds = z["y"].astype(int), z["folds"]
names = list(z["names"]); W = z["Xo"][:, names.index("ser_wide_lm_stack")].astype(np.float64)
S = {os.path.basename(f)[5:-4]: np.load(f)["oof"] for f in sorted(glob.glob(f"{ROOT}/work/dm/strat/full_*.npz"))}
B = S.pop("base")


def zk(v, m):
    u = v[m]; return (u - u.mean()) / u.std()


betas = np.round(np.arange(-0.5, 1.51, 0.05), 2)
mix_gain = np.zeros((5, len(betas)))          # fold x beta: AUC(mix) - AUC(base)
for k in range(5):
    m = folds == k; b, w = zk(B, m), zk(W, m); a0 = roc_auc_score(y[m], b)
    for i, be in enumerate(betas):
        mix_gain[k, i] = roc_auc_score(y[m], (1 - be) * b + be * w) - a0
print("fixed mix (1-beta)*base + beta*wide_lm, fold-mean gain vs base (u): "
      + ", ".join(f"{be:+.2f}:{g*1e5:+.1f}" for be, g in zip(betas, mix_gain.mean(0)) if abs(be * 4 - round(be * 4)) < 1e-9))
best_i = mix_gain.mean(0).argmax()
print(f"best fixed beta {betas[best_i]:+.2f}: {mix_gain.mean(0)[best_i]*1e5:+.2f}u, per fold "
      + " ".join(f"{x*1e5:+.1f}" for x in mix_gain[:, best_i]))
rows = []
for s, p in S.items():
    g, mg, bs = [], [], []
    for k in range(5):
        m = folds == k; b, w, v = zk(B, m), zk(W, m), zk(p, m)
        be = float((v - b) @ (w - b) / ((w - b) @ (w - b)))
        g.append(roc_auc_score(y[m], v) - roc_auc_score(y[m], b))
        mg.append(np.interp(be, betas, mix_gain[k])); bs.append(be)
    g, mg = np.array(g), np.array(mg); r = g - mg
    rows.append((s, np.mean(bs), g.mean(), mg.mean(), r.mean(), r.mean() / (r.std(ddof=1) / np.sqrt(5) + 1e-15), (r > 0).sum()))
rows.sort(key=lambda r: -r[2])
print(f"\n{'strategy':14s} {'beta':>6s} {'gain':>8s} {'mix gain':>9s} {'residual':>9s} {'t5':>6s} up")
for s, be, g, mg, r, t, up in rows:
    print(f"{s:14s} {be:+6.2f} {g*1e5:+7.2f}u {mg*1e5:+8.2f}u {r*1e5:+8.2f}u {t:+6.2f} {up}/5")
keep = [r for r in rows if abs(r[2]) < 3e-4]      # leave out the failed objectives (lda, ridge, mean_all, rank)
print(f"\nacross {len(keep)} strategies with |gain| < 30u: corr(beta, gain) = "
      f"{np.corrcoef([r[1] for r in keep], [r[2] for r in keep])[0, 1]:+.2f}")
