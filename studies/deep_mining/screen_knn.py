"""Transductive/local signal: OOF kNN label means (neighbours of a fold-k row searched only among folds != k rows) in a
standardized raw-feature space, screened vs 0023."""
import sys, time; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
import torch
torch.set_num_threads(12)
from scipy.stats import norm
tr = pd.read_csv(f"{ROOT}/data/train.csv")
y, folds = y_folds()
num = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months", "customer_age",
       "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
cat = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
bools = [c for c in tr.columns if tr[c].dtype == bool]
parts = [norm.ppf((rankdata(tr[c]) - 0.5) / len(tr)) for c in num]
E = np.column_stack(parts)
oh = pd.get_dummies(tr[cat].astype(str)).to_numpy().astype(float) * 0.7
E = np.hstack([E, oh, tr[bools].to_numpy().astype(float)]).astype(np.float32)
# unweighted metric: rank-gauss numerics + 0.7 x one-hot + bools
Et = torch.from_numpy(E)
K = [10, 50, 200]
out = {k: np.zeros(len(y)) for k in K}
t = time.time()
for f in range(5):
    q = np.flatnonzero(folds == f); r = np.flatnonzero(folds != f)
    R = Et[r]; Rn = (R * R).sum(1)
    yr = torch.from_numpy(y[r].astype(np.float32))
    for st in range(0, len(q), 512):
        Q = Et[q[st:st + 512]]
        d = (Q * Q).sum(1)[:, None] - 2 * Q @ R.T + Rn[None, :]
        _, idx = torch.topk(d, max(K), dim=1, largest=False)
        lab = yr[idx]
        for k in K:
            out[k][q[st:st + 512]] = lab[:, :k].mean(1).numpy()
    print(f"fold {f} done {time.time()-t:.0f}s", flush=True)
prior = y.mean()
F = []
for k in K:
    sm = (out[k] * k + prior * 20) / (k + 20)
    F.append(np.log(sm / (1 - sm)))
    print(f"kNN{k} label-mean AUC {roc_auc_score(y, out[k]):.4f}")
F = np.column_stack(F)
np.save(f"{ROOT}/work/dm/knn_oof.npy", F)
level3_screen(F, "level3 [0023, kNN label means k=10/50/200]")
compare(nested_stack(F), label="stack refit 0023 + kNN label means")
