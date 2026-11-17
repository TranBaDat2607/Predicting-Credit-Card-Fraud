"""Original data as an information source: models trained ONLY on the 20k original rows (no synthetic labels, so
fold-independent and leak-free), applied to synthetic train/test, screened as stack members. Plus a 'teacher gap'
feature: original-model logit minus synthetic-model logit."""
import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
tr = pd.read_csv(f"{ROOT}/data/train.csv"); te = pd.read_csv(f"{ROOT}/data/test.csv")
og = pd.read_csv(f"{ROOT}/data/original/credit_card_fraud_2026.csv")
cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
def prep(d):
    X = d[cols].copy()
    for c in cols:
        if X[c].dtype == object or str(X[c].dtype) in ("str", "string"):
            X[c] = pd.Categorical(X[c].astype(str), categories=sorted(set(tr[c].astype(str))))
        elif X[c].dtype == bool:
            X[c] = X[c].astype(int)
    return X
Xo, Xtr, Xte = prep(og), prep(tr), prep(te)
yo = og.is_fraud.to_numpy()
y, folds = y_folds()
preds = {}
for name, params, rounds in [("orig_lgb_l4", dict(num_leaves=4, learning_rate=0.03, min_child_samples=40), 600),
                             ("orig_lgb_l16", dict(num_leaves=16, learning_rate=0.02, min_child_samples=30), 500)]:
    m = lgb.train(dict(objective="binary", verbose=-1, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                       lambda_l2=5, num_threads=12, **params), lgb.Dataset(Xo, yo), rounds)
    preds[name] = (m.predict(Xtr, raw_score=True), m.predict(Xte, raw_score=True))
    print(f"{name}: AUC on synthetic train {roc_auc_score(y, preds[name][0]):.4f}", flush=True)
# logistic on one-hot + standardized numerics
D = pd.get_dummies(pd.concat([og[cols], tr[cols], te[cols]], ignore_index=True).astype({c: str for c in cols if tr[c].dtype == object or str(tr[c].dtype) in ("str","string")}), dtype=float)
D = (D - D.iloc[:len(og)].mean()) / (D.iloc[:len(og)].std() + 1e-9)
D = D.to_numpy(np.float32)
lr = LogisticRegression(C=0.05, max_iter=2000).fit(D[:len(og)], yo)
preds["orig_lr"] = (lr.decision_function(D[len(og):len(og)+len(tr)]), lr.decision_function(D[len(og)+len(tr):]))
print(f"orig_lr: AUC on synthetic train {roc_auc_score(y, preds['orig_lr'][0]):.4f}")
F = np.column_stack([v[0] for v in preds.values()])
np.savez(f"{ROOT}/work/dm/orig_members.npz", oof=F, test=np.column_stack([v[1] for v in preds.values()]), names=list(preds))
for j, k in enumerate(preds):
    compare(nested_stack(logit_rank(F[:, j])), label=f"stack refit 0023 + {k}")
compare(nested_stack(np.column_stack([logit_rank(F[:, j]) for j in range(F.shape[1])])), label="stack refit 0023 + all 3 original-trained")
