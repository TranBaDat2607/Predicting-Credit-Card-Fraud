"""The #36 teacher without the members built on other splits: 0109's recipe on the 103 our-split members of 0023's
pool + 0106-0108 (studies/endgame_six/README.md, #36).

    python studies/endgame_six/clean_teacher.py [--out work/six_inputs_ctl]

A member is on our split when its fold signature F (variance of its per-fold means over the chance variance) is > 5:
then each fold's values come from one model that did not train on that fold. The 5 members with F <= 5 (the two
wide stacks F 0.0, sadam v6 xgb/lgb, slimypunk TabPFN) score a fold-0 row with a model that trained on other fold-0
rows, so a student fitted on their values inside fold 0 can carry those rows' labels across. Without them the teacher's
fold-k values come only from models that never saw fold k.

OOF: 0052's C-bag fitted on the other four folds, margins z-scored over the fold (as stack_plus.py). Test: the C-bag
fitted on all OOF rows, margins z-scored and averaged over C (as stack_plus.py). Writes tclean0109_full_oof.npy and
tclean0109_test.npy.
"""
import argparse, os, sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "studies/stack_strategies"))
sys.path.insert(0, os.path.join(ROOT, "studies/lm_generator"))
from stack_strategies import CS, newton  # noqa: E402
from probe_member import cbag, logit_rank  # noqa: E402

NN = ["0106_pub-megayak-realmlp8", "0107_pub-yekenot-realmlp-ptk", "0108_pub-yekenot-tabm-ptk"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "work/six_inputs_ctl"))
a = ap.parse_args()
z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
y, folds = z["y"].astype(int), z["folds"]
Xo, Xt = z["Xo"].astype(np.float64), z["Xt"].astype(np.float64)
nk = np.bincount(folds)
F = np.array([np.var([Xo[folds == k, j].mean() for k in range(5)], ddof=1) / (Xo[:, j].var() / nk.mean())
              for j in range(Xo.shape[1])])
keep = np.flatnonzero(F > 5)
names = [str(s) for s in z["names"]]
print("dropped (F <= 5):", ", ".join(f"{names[j]} F {F[j]:.1f}" for j in np.flatnonzero(F <= 5)))
Xo, Xt = Xo[:, keep], Xt[:, keep]
for mid in NN:
    Xo = np.column_stack([Xo, logit_rank(np.load(os.path.join(ROOT, "artifacts", mid, "oof.npy")).astype(np.float64))])
    Xt = np.column_stack([Xt, logit_rank(np.load(os.path.join(ROOT, "artifacts", mid, "test.npy")).astype(np.float64))])
mu, sd = Xo.mean(0), Xo.std(0)
Zo, Zt = (Xo - mu) / sd, (Xt - mu) / sd
oof = np.zeros(len(y))
for k in range(5):
    tr, va = folds != k, folds == k
    s = cbag(Zo[tr], y[tr], Zo[va])
    oof[va] = (s - s.mean()) / s.std()
    print(f"fold {k}: clean teacher AUC {roc_auc_score(y[va], s):.5f}", flush=True)
test, w0, b0 = 0.0, None, None
for C in sorted(CS):
    w0, b0, _, _ = newton(Zo, y.astype(np.float64), np.eye(Zo.shape[1]) / C, None, w0, b0)
    s = Zt @ w0 + b0
    test = test + (s - s.mean()) / s.std()
test = test / len(CS)
ref = np.load(os.path.join(ROOT, "artifacts/0109_stack-0052-nn3/oof.npy"))
print(f"clean teacher ({Zo.shape[1]} members): mean fold AUC "
      f"{np.mean([roc_auc_score(y[folds == k], oof[folds == k]) for k in range(5)]):.5f} | 0109 "
      f"{np.mean([roc_auc_score(y[folds == k], ref[folds == k]) for k in range(5)]):.5f}")
os.makedirs(a.out, exist_ok=True)
np.save(os.path.join(a.out, "tclean0109_full_oof.npy"), oof.astype(np.float32))
np.save(os.path.join(a.out, "tclean0109_test.npy"), test.astype(np.float32))
print("wrote", a.out)
