"""Step 0: is the stacker fit itself reproducible? 0023 was fitted with sklearn newton-cholesky, which falls back to
lbfgs on these collinear members and may stop short (src/stack.py NewtonLR docstring). Fit fold k at C=0.03 with
sklearn (thread count from the environment) and with exact damped Newton; report fold AUC vs logged 0023 and the
penalized objective of each solution (lower = closer to the true optimum)."""
import os, sys, time, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "studies/stack_strategies")
from stack import NewtonLR
from dmlib import cache, oof0023
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
c = cache(); X, y, f = c["Xo"], c["y"].astype(float), c["folds"]; ref = oof0023()
C = 0.03
def obj(w, b, Xa, ya):
    z = Xa.astype(np.float64) @ w + b
    return np.sum(np.logaddexp(0, z) - ya * z) + 0.5 * np.sum(w * w) / C
for k in [int(a) for a in sys.argv[1:]]:
    tr, va = f != k, f == k
    t = time.time(); m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(X[tr], y[tr]); ts = time.time() - t
    t = time.time(); n = NewtonLR(C).fit(X[tr], y[tr]); tn = time.time() - t
    a0 = roc_auc_score(y[va], ref[va]); a1 = roc_auc_score(y[va], m.decision_function(X[va])); a2 = roc_auc_score(y[va], n.decision_function(X[va]))
    o1, o2 = obj(m.coef_[0], m.intercept_[0], X[tr], y[tr]), obj(n.coef_[0], n.intercept_[0], X[tr], y[tr])
    print(f"threads={os.environ.get('OMP_NUM_THREADS','all')} fold {k}: logged0023 {a0:.7f} | sklearn {a1:.7f} ({(a1-a0)*1e5:+.2f}u, obj {o1:.3f}, {ts:.0f}s) "
          f"| exact Newton {a2:.7f} ({(a2-a0)*1e5:+.2f}u, obj {o2:.3f}, {n.n_iter_} it, {tn:.0f}s) | obj gap {o1-o2:+.3f}", flush=True)
