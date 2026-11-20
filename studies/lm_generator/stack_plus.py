"""The 0052 stack (C-bag of exact-Newton logistic fits over 0023's 108 members) with extra members appended, logged.

    python studies/lm_generator/stack_plus.py --name stack_0052_n42 --add 0103_lm-n42 [--add <id> ...]

OOF: in outer fold k the C-bag is fitted on the other four folds and scores fold k, its margins z-scored over the fold
(exactly 0052's recipe; the C-bag has no hyperparameter to choose, so no inner CV). Test: the C-bag fitted on all OOF
rows (studies/stack_strategies/strat_final.py). Member views as in work/dm/stack_cache.py: logit-rank over the OOF rows
and, separately, over the test rows, both standardised with the OOF mean/std. Parent: 0052.
"""
import argparse, json, os, sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "studies/stack_strategies"))
sys.path.insert(0, os.path.join(ROOT, "studies/lm_generator"))
sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
from stack_strategies import CS, newton  # noqa: E402
from probe_member import logit_rank, cbag  # noqa: E402
from kgkit.experiment import Ledger  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--check", action="store_true", help="no member added, nothing logged: must reproduce 0052")
ap.add_argument("--add", action="append", default=[], help="ledger id of a member (artifacts/<id>/oof.npy, test.npy)")
ap.add_argument("--notes", default="")
ap.add_argument("--parent", default="0052_strat-full-cbag", help="the record this one is compared with")
a = ap.parse_args()

z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
Xo, Xt, y, folds = z["Xo"].astype(np.float64), z["Xt"].astype(np.float64), z["y"].astype(int), z["folds"]
for mid in a.add:
    o = np.load(os.path.join(ROOT, "artifacts", mid, "oof.npy")).astype(np.float64)
    t = np.load(os.path.join(ROOT, "artifacts", mid, "test.npy")).astype(np.float64)
    assert o.shape == (len(y),) and t.shape == (Xt.shape[0],) and np.isfinite(o).all() and np.isfinite(t).all(), mid
    Xo = np.column_stack([Xo, logit_rank(o)]); Xt = np.column_stack([Xt, logit_rank(t)])
mu, sd = Xo.mean(0), Xo.std(0)
Zo, Zt = (Xo - mu) / sd, (Xt - mu) / sd

oof, scores = np.zeros(len(y)), []
for k in range(5):
    tr, va = folds != k, folds == k
    oof[va] = cbag(Zo[tr], y[tr], Zo[va])
    scores.append(roc_auc_score(y[va], oof[va]))
    print(f"fold {k}: AUC {scores[-1]:.6f}", flush=True)
test, w0, b0 = 0.0, None, None
for C in sorted(CS):
    w0, b0, _, _ = newton(Zo, y.astype(np.float64), np.eye(Zo.shape[1]) / C, None, w0, b0)
    s = Zt @ w0 + b0
    test = test + (s - s.mean()) / s.std()
test = test / len(CS)
cv = roc_auc_score(y, oof)
print(f"pooled OOF AUC {cv:.6f}; mean fold {np.mean(scores):.6f}")
if a.check:
    from scipy.stats import spearmanr
    ref = os.path.join(ROOT, "artifacts/0052_strat-full-cbag")
    ro, rt = np.load(f"{ref}/oof.npy"), np.load(f"{ref}/test.npy")
    print("vs 0052: fold AUC diffs (u)", [round((s - roc_auc_score(y[folds == k], ro[folds == k])) * 1e5, 3) for k, s in enumerate(scores)],
          f"| OOF max |diff| {np.abs(oof - ro).max():.2e} | test Spearman {spearmanr(test, rt)[0]:.10f}")
    sys.exit(0)
assert a.add, "--add <id> (or --check)"
rec = Ledger().log(a.name, cv, fold_scores=scores, model="stack_cbag",
                   params={"recipe": "0052 C-bag (exact Newton, C in " + json.dumps(CS) + ")", "pool": "0023's 108 members",
                           "added": a.add, "script": "studies/lm_generator/stack_plus.py"},
                   features=["0023 pool"] + a.add, notes=a.notes, oof=oof, test_pred=test,
                   parent=a.parent, tags=["stack"])
print("logged", rec["id"])
