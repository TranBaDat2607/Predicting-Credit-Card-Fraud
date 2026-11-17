"""Segment-gated stacking: member weights allowed to differ inside No-Auth x CVV<=1 (and per auth x cvv family)."""
import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
tr = pd.read_csv(f"{ROOT}/data/train.csv", usecols=["auth_method", "cvv_retry_count", "merchant_category"])
c = cache(); y, folds = c["y"], c["folds"]; X = c["Xo"]
seg = ((tr.auth_method == "No Authentication") & (tr.cvv_retry_count <= 1)).to_numpy().astype(np.float32)
# (1) full interaction: X, X*seg, seg (shared + deviation, same L2)
for C in [0.03, 0.01]:
    Z = np.hstack([X, X * seg[:, None], seg[:, None]])
    oof = np.zeros(len(y))
    for k in range(5):
        trm, va = folds != k, folds == k
        oof[va] = fit_lr(Z[trm], y[trm], C).decision_function(Z[va])
    compare(oof, label=f"gated stack (108 x seg interactions) C={C}")
# (2) family-mean interactions only (few params): mean logit of LM / GBDT-ish / GLM / NN / stacks x seg
names = list(c["names"])
fam = {"lm": [i for i, n in enumerate(names) if "lm_" in n],
       "wide": [i for i, n in enumerate(names) if n.startswith("ser_wide")],
       "glm": [i for i, n in enumerate(names) if "glm" in n],
       "nn": [i for i, n in enumerate(names) if "realmlp" in n or "tabpfn" in n or "gpdvae" in n]}
F = np.column_stack([X[:, v].mean(1) for v in fam.values()])
cells = pd.get_dummies(tr.auth_method.astype(str) + "_" + tr.cvv_retry_count.clip(0, 2).astype(str)).to_numpy().astype(np.float32)
Z = np.hstack([X, F * seg[:, None], seg[:, None]])
oof = np.zeros(len(y))
for k in range(5):
    trm, va = folds != k, folds == k
    oof[va] = fit_lr(Z[trm], y[trm], 0.03).decision_function(Z[va])
compare(oof, label="stack + family-mean x seg (5 params)")
# (3) per auth x cvv cell intercepts (cross-cell calibration)
Z = np.hstack([X, cells])
oof = np.zeros(len(y))
for k in range(5):
    trm, va = folds != k, folds == k
    oof[va] = fit_lr(Z[trm], y[trm], 0.03).decision_function(Z[va])
compare(oof, label="stack + 15 auth x cvv cell intercepts")
