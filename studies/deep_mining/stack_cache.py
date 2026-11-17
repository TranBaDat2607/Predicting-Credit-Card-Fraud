"""Cache the exact 0023 member matrix (logit ranks, standardized) for fast nested-stack screens.
0023 = src/stack.py --members-set all --add q17 --drop q17_sameer_glm10f, own 0004."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "src")
os.environ.setdefault("KGKIT_HOME", "")
from stack import PUBLIC, SETS, load_pred, logit_rank, check_folds
from pathlib import Path
y = pd.read_csv("data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy().astype(int)
folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
check_folds(folds, y, ["q17"])
members = [("own_0004_lgbm-leaves4-valuete", Path("artifacts/0004_lgbm-leaves4-valuete/oof.npy"),
            Path("artifacts/0004_lgbm-leaves4-valuete/test.npy"))]
for s in SETS["all"] + ["q17"]:
    members += PUBLIC[s]
members = [m for m in members if m[0] != "q17_sameer_glm10f"]
names, Xo, Xt = [], [], []
for n, fo, ft in members:
    names.append(n); Xo.append(logit_rank(load_pred(fo).astype(np.float64))); Xt.append(logit_rank(load_pred(ft).astype(np.float64)))
Xo, Xt = np.column_stack(Xo), np.column_stack(Xt)
mu, sd = Xo.mean(0), Xo.std(0)
Xo, Xt = ((Xo - mu) / sd).astype(np.float32), ((Xt - mu) / sd).astype(np.float32)
np.savez("work/dm/stack0023_cache.npz", Xo=Xo, Xt=Xt, names=np.array(names), y=y, folds=folds)
print(len(names), "members cached", Xo.shape, Xt.shape)
