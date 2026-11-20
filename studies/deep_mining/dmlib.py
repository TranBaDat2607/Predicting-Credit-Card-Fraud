"""Deep-mining helpers: fast nested-stack screens against 0023 on the frozen folds."""
import sys, os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = "/home/nammovuivui/playground-series-s6e11"
_C = None

def cache():
    global _C
    if _C is None:
        z = np.load(f"{ROOT}/work/dm/stack0023_cache.npz", allow_pickle=False)
        _C = {k: z[k] for k in z.files}
    return _C

def y_folds():
    c = cache(); return c["y"], c["folds"]

def oof0023():
    return np.load(f"{ROOT}/artifacts/0023_stack-pub-all-q17-nosameer/oof.npy")

def test0023():
    return np.load(f"{ROOT}/artifacts/0023_stack-pub-all-q17-nosameer/test.npy")

def logit_rank(v):
    r = rankdata(v, method="average")
    return logit((r - 0.5) / len(v)).astype(np.float32)

def std(Z):
    Z = np.asarray(Z, np.float64)
    if Z.ndim == 1: Z = Z[:, None]
    return ((Z - Z.mean(0)) / (Z.std(0) + 1e-12)).astype(np.float32)

def fit_lr(X, y, C):
    return LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(X, y)

def nested_stack(extra=None, C=0.03, base=True, folds_only=None):
    """refit the 0023 recipe (fixed C, no inner selection: 0023 chose C=0.03 in every fold) with optional extra
    columns (n x k, already standardized). Returns OOF decision values."""
    c = cache(); y, folds = c["y"], c["folds"]
    X = c["Xo"] if base else np.zeros((len(y), 0), np.float32)
    if extra is not None:
        X = np.hstack([X, std(extra)])
    oof = np.zeros(len(y))
    for k in (folds_only if folds_only is not None else range(5)):
        tr, va = folds != k, folds == k
        oof[va] = fit_lr(X[tr], y[tr], C).decision_function(X[va])
    return oof

def per_fold(p, mask=None):
    y, folds = y_folds()
    return np.array([roc_auc_score(y[folds == k], p[folds == k]) for k in range(5)])

def compare(p_new, p_ref=None, label="", rope=2e-4):
    """paired per-fold comparison vs 0023 OOF (or p_ref)."""
    y, folds = y_folds()
    if p_ref is None: p_ref = oof0023()
    a, b = per_fold(p_new), per_fold(p_ref)
    d = a - b
    t = d.mean() / (d.std(ddof=1) / np.sqrt(5) + 1e-12)
    pooled = roc_auc_score(y, p_new) - roc_auc_score(y, p_ref)
    print(f"{label:45s} pooled {roc_auc_score(y, p_new):.5f} ({pooled:+.2e}) | fold-mean d {d.mean():+.2e} "
          f"t={t:+.2f} up {int((d>0).sum())}/5 | " + " ".join(f"{x:+.1e}" for x in d), flush=True)
    return d

def level3_screen(feat, label="", C=1.0):
    """diagnostic (slightly optimistic): nested LR on [0023 OOF logit, feat]; 0023's OOF for training rows came from
    stackers that saw the scored fold, low dof so the leak is small. feat: n x k."""
    y, folds = y_folds()
    s = oof0023()
    Z = np.hstack([std(s), std(feat)])
    oof = np.zeros(len(y))
    for k in range(5):
        tr, va = folds != k, folds == k
        oof[va] = fit_lr(Z[tr], y[tr], C).decision_function(Z[va])
    return compare(oof, s, label)
