"""Log the deep-mining screen stacks (0023 recipe, C=0.03 fixed, + candidate columns) to the ledger, OOF only."""
import sys, os, subprocess; sys.path.insert(0, "studies/deep_mining"); sys.path.insert(0, os.environ["KGKIT_HOME"])
from dmlib import *
from kgkit.experiment import Ledger
y, folds = y_folds(); n = len(y)
tr = pd.read_csv(f"{ROOT}/data/train.csv", usecols=["auth_method", "cvv_retry_count"])
m = np.load("work/dm/memo_all24.npy")[:n].astype(float)
orig = np.load("work/dm/orig_members.npz")["oof"]
cands = {
    "dm-memo-orig-match": (np.column_stack([m[:, 0], m[:, 1], m[:, 0] - m[:, 1]]), "class-specific memorization: max #exact matching columns with original fraud rows vs equal-size original legit subsets (3 cols)"),
    "dm-forensic-aggregates": (np.load("work/dm/forensic_feats.npy")[:n], "8 row-level generator-forensic aggregates (#short decimals, #int floats, #round, mean/min log value-frequency, #rare, #mode, last-digit sum)"),
    "dm-knn-labels": (np.load("work/dm/knn_oof.npy"), "OOF kNN label means k=10/50/200 (neighbours of fold-k rows searched only in folds != k), rank-gauss numerics + one-hot"),
    "dm-original-trained": (np.column_stack([logit_rank(orig[:, j]) for j in range(orig.shape[1])]), "3 models trained only on the 20k original rows (LGBM l4/l16, LR), applied to synthetic"),
    "dm-chowliu-llr": (logit_rank(np.load("work/dm/chowliu_oof.npy")), "class-conditional Chow-Liu tree Bayesian networks (32-bin numerics), fold-fitted, LLR"),
}
L = Ledger(); ids = []
for name, (F, note) in cands.items():
    p = nested_stack(F)
    fs = per_fold(p)
    r = L.log(name, roc_auc_score(y, p), fold_scores=fs, model="stack_logreg", params={"recipe": "0023 members, C=0.03 fixed", "extra_cols": int(np.atleast_2d(F.T).shape[0])},
              features=[name], notes="deep-mining screen: 0023 + " + note, oof=p, parent="0023_stack-pub-all-q17-nosameer", tags=["stack", "screen", "deep-mining"])
    ids.append(r["id"]); print(r["id"], round(roc_auc_score(y, p), 5))
# gated stack
seg = ((tr.auth_method == "No Authentication") & (tr.cvv_retry_count <= 1)).to_numpy().astype(np.float32)
c = cache(); X = c["Xo"]; Z = np.hstack([X, X * seg[:, None], seg[:, None]]); p = np.zeros(n)
for k in range(5):
    p[folds == k] = fit_lr(Z[folds != k], y[folds != k], 0.01).decision_function(Z[folds == k])
r = L.log("dm-gated-stack-noauth-cvv01", roc_auc_score(y, p), fold_scores=per_fold(p), model="stack_logreg",
          params={"recipe": "0023 members + members x segment + segment, C=0.01"}, notes="deep-mining screen: segment-gated stack, weights free inside No Authentication x cvv<=1",
          oof=p, parent="0023_stack-pub-all-q17-nosameer", tags=["stack", "screen", "deep-mining"])
ids.append(r["id"]); print(r["id"], round(roc_auc_score(y, p), 5))
open("work/dm/screen_ids.txt", "w").write("\n".join(ids))
