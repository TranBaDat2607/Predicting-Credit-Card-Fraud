"""LM typicality columns from the n42 LM's per-order outputs (studies/lm_typicality/README.md).

    python studies/lm_typicality/build.py            # logs lm_typicality_n42 and lm_typicality_x_0103

OOF: work/lmstate/s6e11-lm-n42-*/lm/out/n42/oof_<f>.npy [rows of fold f, 10 orders, 2 labels] (log q(x | False/True)).
Test: test_<f>.npy [test rows, 4 orders, 2 labels] of each fold model.
"""
import glob, os, sys, time
import numpy as np, pandas as pd
from scipy.special import logsumexp
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
from kgkit.experiment import Ledger  # noqa: E402

t0 = time.time()
y = pd.read_csv(os.path.join(ROOT, "data/train.csv"), usecols=["is_fraud"]).is_fraud.to_numpy()
folds = pd.read_csv(os.path.join(ROOT, "data/folds.csv"))["fold"].to_numpy()
src = lambda kind, f: sorted(glob.glob(os.path.join(ROOT, f"work/lmstate/s6e11-lm-n42-*/lm/out/n42/{kind}_{f}.npy")))[0]
lqx_o = np.full(len(y), np.nan)
lqx_t = []
for f in range(5):
    va = np.flatnonzero(folds == f)
    ll = np.load(src("oof", f)).astype(np.float64)
    assert ll.shape == (len(va), 10, 2), ll.shape
    lqx_o[va] = logsumexp(ll, 2).mean(1)
    lt = np.load(src("test", f)).astype(np.float64)
    assert lt.shape[1:] == (4, 2), lt.shape
    lqx_t.append(logsumexp(lt, 2).mean(1))
lqx_t = np.mean(lqx_t, 0)
assert np.isfinite(lqx_o).all() and np.isfinite(lqx_t).all()
z = lambda v: norm.ppf((rankdata(v) - 0.5) / len(v))
lm_o = np.load(os.path.join(ROOT, "artifacts/0103_lm-n42/oof.npy")).astype(np.float64)
lm_t = np.load(os.path.join(ROOT, "artifacts/0103_lm-n42/test.npy")).astype(np.float64)
x_o, x_t = z(lm_o) * z(lqx_o), z(lm_t) * z(lqx_t)
fs = lambda v: [roc_auc_score(y[folds == f], v[folds == f]) for f in range(5)]
print(f"lqx: AUC {roc_auc_score(y, lqx_o):.5f}; train mean {lqx_o.mean():.3f} sd {lqx_o.std():.3f} | test mean {lqx_t.mean():.3f} sd {lqx_t.std():.3f}")
print(f"lqx x 0103: AUC {roc_auc_score(y, x_o):.5f}")
L = Ledger()
common = dict(parent="0109_stack-0052-nn3", tags=["lm", "typicality", "feature"],
              features=["n42 LM per-order log q(x | y), both labels"], runtime_s=round(time.time() - t0, 1))
r1 = L.log("lm_typicality_n42", roc_auc_score(y, lqx_o), fold_scores=fs(lqx_o), model="lm_marginal_loglik",
           params={"source": "n42 LM (0103) fold models", "agg": "LSE over labels (equal weights), mean over orders",
                   "orders_oof": 10, "orders_test": "4 x 5 fold models"},
           notes="log q(x) under the n42 LM: row typicality (studies/lm_typicality). AUC < 0.5: frauds are less typical.",
           oof=lqx_o, test_pred=lqx_t, **common)
r2 = L.log("lm_typicality_x_0103", roc_auc_score(y, x_o), fold_scores=fs(x_o), model="interaction",
           params={"columns": "z(0103) * z(lqx)", "z": "Gaussian rank within train / within test"},
           notes="interaction of the LM's LLR (0103) with its row typicality (studies/lm_typicality)",
           oof=x_o, test_pred=x_t, **common)
print("logged", r1["id"], r2["id"])
