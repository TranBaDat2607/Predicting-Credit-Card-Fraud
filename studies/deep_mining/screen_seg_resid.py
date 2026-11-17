"""Dedicated in-segment residual booster: LightGBM on raw features inside No-Auth x CVV<=1 with init_score = 0023 OOF
logit; early stop on an inner 20% slice of the training part (never on the scored fold)."""
import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
import lightgbm as lgb
tr = pd.read_csv(f"{ROOT}/data/train.csv")
y, folds = y_folds(); s = oof0023()
seg = ((tr.auth_method == "No Authentication") & (tr.cvv_retry_count <= 1)).to_numpy()
X = tr.drop(columns=["id", "is_fraud"]).copy()
for c in X.columns:
    if X[c].dtype == object or str(X[c].dtype) in ("str", "string", "bool"):
        X[c] = X[c].astype("category")
from sklearn.linear_model import LogisticRegression
base = s.copy()  # decision values; calibrate per fold below
out = s.copy()
rng = np.random.default_rng(0)
for leaves in [4, 8]:
    out = s.copy(); ntrees = []
    for k in range(5):
        trm = (folds != k) & seg; va = (folds == k) & seg
        cal = LogisticRegression().fit(s[folds != k][:, None], y[folds != k])
        init = cal.decision_function(s[:, None])
        idx = np.flatnonzero(trm); inner = rng.random(len(idx)) < 0.2
        a, b = idx[~inner], idx[inner]
        m = lgb.train(dict(objective="binary", num_leaves=leaves, learning_rate=0.02, min_child_samples=100,
                           feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12),
                      lgb.Dataset(X.iloc[a], y[a], init_score=init[a]), 2000,
                      valid_sets=[lgb.Dataset(X.iloc[b], y[b], init_score=init[b])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        ntrees.append(m.best_iteration)
        out[va] = init[va] + m.predict(X.iloc[np.flatnonzero(va)], raw_score=True, num_iteration=m.best_iteration)
        out[(folds == k) & ~seg] = init[(folds == k) & ~seg]
    print("trees per fold", ntrees)
    compare(out, label=f"in-segment residual booster leaves={leaves}")
    print(f"   within-seg AUC {roc_auc_score(y[seg], out[seg]):.5f} vs 0023 {roc_auc_score(y[seg], s[seg]):.5f}")
