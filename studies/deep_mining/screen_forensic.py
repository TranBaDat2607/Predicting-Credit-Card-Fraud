"""Row-level generator-forensic aggregates (string formatting, roundness, rarity, typicality) screened vs 0023."""
import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
trs = pd.read_csv(f"{ROOT}/data/train.csv", dtype=str); tes = pd.read_csv(f"{ROOT}/data/test.csv", dtype=str)
n = len(trs)
A = pd.concat([trs.drop(columns="is_fraud"), tes], ignore_index=True)
cols = [c for c in A.columns if c != "id"]
f2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
f1 = ["velocity_score", "merchant_risk_score"]
F = {}
F["n_short_dec"] = sum((A[c].str.split(".").str[1].fillna("").str.len() == 1).astype(int) for c in f2)
F["n_int_float"] = sum((A[c].astype(float) % 1 == 0).astype(int) for c in f2 + f1)
F["n_round5"] = sum(((A[c].astype(float) * 100).round() % 500 == 0).astype(int) for c in f2)
logf = []
for c in cols:
    vc = A[c].map(A[c].value_counts()); logf.append(np.log(vc.to_numpy()))
L = np.column_stack(logf)
F["mean_logfreq"] = L.mean(1)
F["min_logfreq"] = L.min(1)
F["n_rare3"] = (L <= np.log(3)).sum(1)
F["n_mode"] = sum((A[c] == A[c].mode()[0]).astype(int) for c in cols)
F["last_digit_sum"] = sum(A[c].str[-1].astype(int) for c in f2 + f1)
X = np.column_stack([np.asarray(v, float) for v in F.values()])
y, folds = y_folds()
for j, k in enumerate(F):
    print(f"{k:16s} AUC {roc_auc_score(y, X[:n, j]):.4f}")
level3_screen(X[:n], "level3 [0023, 8 forensic aggregates]")
compare(nested_stack(X[:n]), label="stack refit 0023 + 8 forensic aggregates")
np.save(f"{ROOT}/work/dm/forensic_feats.npy", X)
