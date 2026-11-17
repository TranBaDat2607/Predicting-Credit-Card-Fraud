"""Near-duplicate structure among synthetic rows (train+test): do rows share multi-column exact value combos beyond
chance (shuffled-column null)? If so, do train pairs agree on the label beyond what the 0023 stack predicts?"""
import sys, itertools; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
tr = pd.read_csv(f"{ROOT}/data/train.csv"); te = pd.read_csv(f"{ROOT}/data/test.csv")
df = pd.concat([tr.drop(columns="is_fraud"), te], ignore_index=True)
n_tr = len(tr)
cols = [c for c in df.columns if c != "id"]
hi = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"]
rng = np.random.default_rng(0)
def pairs_sharing(D):
    """number of unordered row pairs with identical values on all columns of D"""
    k = pd.util.hash_pandas_object(D, index=False).to_numpy()
    _, c = np.unique(k, return_counts=True)
    return int((c * (c - 1) // 2).sum()), c
print("pairs of rows (train+test) sharing exact values, observed vs column-shuffled null")
for r in [2, 3]:
    res = []
    for combo in itertools.combinations(hi, r):
        obs, _ = pairs_sharing(df[list(combo)])
        Dn = df[list(combo)].copy()
        for c in combo[1:]:
            Dn[c] = rng.permutation(Dn[c].to_numpy())
        null, _ = pairs_sharing(Dn)
        res.append((combo, obs, null))
    res.sort(key=lambda x: -(x[1] + 1) / (x[2] + 1))
    for combo, obs, null in res[:8]:
        print(f"  {'x'.join(c[:8] for c in combo):45s} obs {obs:9d} null {null:9d} ratio {(obs+1)/(null+1):.2f}")
# full-row near duplicates: rows matching on all columns except one (leave-one-column-out exact match)
print("rows matching another row on all-but-one column (23 of 24 cols):")
tot = 0
y = tr.is_fraud.to_numpy()
s = oof0023()
from sklearn.linear_model import LogisticRegression
p = LogisticRegression().fit(s[:, None], y).predict_proba(s[:, None])[:, 1]
for drop in cols:
    k = pd.util.hash_pandas_object(df[[c for c in cols if c != drop]], index=False).to_numpy()
    u, inv, c = np.unique(k, return_inverse=True, return_counts=True)
    m = c[inv] > 1
    if m.sum():
        print(f"  without {drop:30s}: {m.sum()} rows in {int((c>1).sum())} groups")
        tot += m.sum()
print("total", tot)
# 20-of-24: all columns except the 4 lowest-cardinality noise columns? instead check categorical+bool+int full match groups
lowcard = [c for c in cols if df[c].nunique() <= 64]
k = pd.util.hash_pandas_object(df[lowcard], index=False).to_numpy()
u, inv, c = np.unique(k, return_inverse=True, return_counts=True)
print(f"groups on all {len(lowcard)} low-card columns: {len(u)} groups, mean size {c.mean():.2f}, max {c.max()}")
