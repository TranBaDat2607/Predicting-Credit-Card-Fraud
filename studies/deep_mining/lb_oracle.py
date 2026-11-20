"""Leaderboard-gap bound: on a fake test drawn from 0023's OOF (honest), how much public AUC (60k rows) is gained by
fixing only the k lowest-ranked public positives (moving them to the top)? And the private effect (none)."""
import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
y, folds = y_folds(); s = oof0023()
rng = np.random.default_rng(0)
res = []
for rep in range(20):
    idx = rng.choice(len(y), 300000, replace=False)
    pub = idx[:60000]; yy, ss = y[pub], s[pub].copy()
    base = roc_auc_score(yy, ss)
    order = np.argsort(ss[yy == 1])  # lowest-scored positives first
    pos_idx = np.flatnonzero(yy == 1)[order]
    row = [base]
    for k in [1, 3, 5, 10, 20, 30, 50]:
        s2 = ss.copy(); s2[pos_idx[:k]] = ss.max() + 1
        row.append(roc_auc_score(yy, s2) - base)
    res.append(row)
res = np.array(res)
print(f"fake public AUC (60k rows, ~{int(0.0167*60000)} positives): {res[:,0].mean():.5f} +/- {res[:,0].std():.5f} (sd over draws)")
for j, k in enumerate([1, 3, 5, 10, 20, 30, 50]):
    print(f"  fix the {k:2d} lowest-ranked public positives: public +{res[:, j+1].mean()*1e5:6.1f}u (sd {res[:, j+1].std()*1e5:.1f}u)")
# where do they sit? percentile of the k-th lowest positive among negatives
pub = rng.choice(len(y), 60000, replace=False); yy, ss = y[pub], s[pub]
neg = np.sort(ss[yy == 0]); pos = np.sort(ss[yy == 1])
for k in [1, 5, 10, 20, 50, 100]:
    print(f"  {k:3d}-th lowest public positive sits above {np.searchsorted(neg, pos[k-1])/len(neg)*100:.1f}% of public negatives")
