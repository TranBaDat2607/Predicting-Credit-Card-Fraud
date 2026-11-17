"""Equal-weight logit-rank average of finished stacks (finals hedge, backlog #19). No weights are fitted, so the
averaged nested OOFs stay nested. A member is a ledger id or ser:<name> (goodpjw2008's published nested stack).

    python src/avg_blend.py --name hedge_0023_widelm --members 0023_stack-pub-all-q17-nosameer ser:wide_lm_stack
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
from kgkit.experiment import Ledger

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--members", nargs="+", required=True)
ap.add_argument("--parent", default=None)
ap.add_argument("--notes", default="")
a = ap.parse_args()
SER = "data/ext/s6e11-fraud-series-artifacts/"
lr = lambda v: logit((rankdata(v) - 0.5) / len(v))
def load(m):
    if m.startswith("ser:"):
        return np.load(SER + m[4:] + "_nested.npy"), np.load(SER + m[4:] + "_test.npy")
    return np.load(f"artifacts/{m}/oof.npy"), np.load(f"artifacts/{m}/test.npy")
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.values
f = pd.read_csv("data/folds.csv").fold.values
P = [load(m) for m in a.members]
oof = np.mean([lr(o) for o, _ in P], 0)
test = np.mean([lr(t) for _, t in P], 0)
scores = [roc_auc_score(y[f == k], oof[f == k]) for k in range(5)]
cv = roc_auc_score(y, oof)
print(f"[{a.name}] CV {cv:.5f} | folds " + " ".join(f"{s:.5f}" for s in scores))
rec = Ledger().log(a.name, cv, fold_scores=scores, model="avg_blend", oof=oof, test_pred=test,
                   params={"members": a.members, "weights": "equal logit-rank"}, features=a.members,
                   notes=a.notes, parent=a.parent, tags=["blend", "hedge"])
ids = pd.read_csv("data/test.csv", usecols=["id"]).id.values
out = f"subs/{rec['id']}.csv"
pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-test))}).to_csv(out, index=False)
Ledger().update(rec["id"], submission=out)
print("logged", rec["id"], "->", out)
