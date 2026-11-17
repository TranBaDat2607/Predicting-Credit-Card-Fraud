"""Simulated public-LB probing with a group-testing prober (no labels used except through the public AUC oracle).
Fake test = 300k rows of 0023's honest OOF; public = a hidden random 60k; the oracle returns public AUC rounded
to 5 decimals. Prober: move a group of low-scored rows to the top, read the AUC change, keep groups whose gain
beats the expected cost of the public negatives inside them, bisect, and finally move every isolated group to the top."""
import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
y_all, folds = y_folds(); s_all = oof0023()

def fast_auc(yb, sc):
    r = rankdata(sc); n1 = yb.sum(); n0 = len(yb) - n1
    return (r[yb == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def run(seed, budget, pool_frac=0.40, z=2.5, gmin=24):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y_all), 300000, replace=False)
    y, s = y_all[idx], s_all[idx].astype(np.float64)
    pub = np.zeros(300000, bool); pub[rng.choice(300000, 60000, replace=False)] = True
    yp = y[pub]
    used = [0]
    def oracle(sc):
        used[0] += 1
        return round(fast_auc(yp, sc[pub]), 5)
    A0 = oracle(s)
    top = s.max() + 1.0
    order = np.argsort(s)
    pool = order[: int(pool_frac * 300000)]
    # prober's cost model from the training OOF (not the test labels): expected #public positives above a score
    tr_pos = np.sort(s_all[y_all == 1]); n1_est = 0.0167 * 60000; n0_est = 60000 - n1_est
    def exp_cost(G):  # expected AUC loss from the public negatives in G when moved to the top
        above = n1_est * (1 - np.searchsorted(tr_pos, s[G]) / len(tr_pos))
        mu = 0.2 * above.sum() / (n1_est * n0_est)
        sd = np.sqrt(0.2 * 0.8 * (above ** 2).sum()) / (n1_est * n0_est)
        return mu, sd
    n_groups = max(4, int(budget * 0.55))
    groups = np.array_split(rng.permutation(pool), n_groups)
    cand = []
    for G in groups:
        if used[0] >= budget: break
        sc = s.copy(); sc[G] = top
        d = oracle(sc) - A0
        mu, sd = exp_cost(G)
        if d + mu > z * sd + 1e-5:
            cand.append((d + mu, G))
    cand.sort(key=lambda x: -x[0])
    found = []
    stack = [G for _, G in cand]
    while stack and used[0] < budget:
        G = stack.pop(0)
        if len(G) <= gmin:
            found.append(G); continue
        h1, h2 = G[: len(G) // 2], G[len(G) // 2:]
        sc = s.copy(); sc[h1] = top
        d1 = oracle(sc) - A0; mu1, sd1 = exp_cost(h1)
        if used[0] >= budget: break
        sc = s.copy(); sc[h2] = top
        d2 = oracle(sc) - A0; mu2, sd2 = exp_cost(h2)
        for h, d, mu, sd in [(h1, d1, mu1, sd1), (h2, d2, mu2, sd2)]:
            if d + mu > z * sd + 1e-5:
                stack.insert(0, h)
    # final: move every isolated group (and unfinished candidates small enough) to the top
    fin = s.copy()
    for G in found: fin[G] = top
    gain_pub = fast_auc(yp, fin[pub]) - fast_auc(yp, s[pub])
    gain_priv = fast_auc(y[~pub], fin[~pub]) - fast_auc(y[~pub], s[~pub])
    return gain_pub, gain_priv, len(found), used[0]

import itertools
cfgs = [dict(), dict(gmin=1), dict(gmin=1, pool_frac=0.30, z=2.0), dict(gmin=4, pool_frac=0.30, z=2.0)]
for cfg, budget in itertools.product(cfgs, [64, 161]):
    r = np.array([run(seed, budget, **cfg) for seed in range(8)])
    print(cfg, end=" ")
    print(f"budget {budget:3d} probes: public {r[:,0].mean()*1e5:+7.1f}u (min {r[:,0].min()*1e5:+.0f}, max {r[:,0].max()*1e5:+.0f}) | "
          f"private {r[:,1].mean()*1e5:+6.1f}u | groups moved {r[:,2].mean():.1f} | probes used {r[:,3].mean():.0f}", flush=True)
