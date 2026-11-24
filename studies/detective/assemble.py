"""Assemble Detective folds (kernels/detective outputs: det/oof_<f>.npy, det/test_<f>.npy) into a member.

    python studies/detective/assemble.py --dirs "data/ext/kout-s6e11-detective-*/det" --preview   # folds so far -> work/
    python studies/detective/assemble.py --dirs "..." --name detective_d42                        # all 5 -> ledger

OOF of fold f = mean over field orders of the True-vs-False log-odds (fold f's rows, train order, our split; checked).
Test = mean over the five fold models of their mean over orders. --preview writes work/detective_partial_oof.npy (NaN
outside the folds present), which studies/endgame_six/fold0_screen.py reads with --fold k.
"""
import argparse, glob, os, sys, time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))

ap = argparse.ArgumentParser()
ap.add_argument("--dirs", action="append", required=True, help="glob(s) of det/ output folders")
ap.add_argument("--name", default="detective")
ap.add_argument("--parent", default="0109_stack-0052-nn3")
ap.add_argument("--notes", default="")
ap.add_argument("--preview", action="store_true")
a = ap.parse_args()
t0 = time.time()
y = pd.read_csv(os.path.join(ROOT, "data/train.csv"), usecols=["is_fraud"]).is_fraud.to_numpy().astype(int)
folds = pd.read_csv(os.path.join(ROOT, "data/folds.csv"))["fold"].to_numpy()
dirs = sorted({d for pat in a.dirs for d in glob.glob(pat)})
oof = np.full(len(y), np.nan)
tests, scores, Ks = [], [], []
for f in range(5):
    fo = [os.path.join(d, f"oof_{f}.npy") for d in dirs if os.path.exists(os.path.join(d, f"oof_{f}.npy"))]
    ft = [os.path.join(d, f"test_{f}.npy") for d in dirs if os.path.exists(os.path.join(d, f"test_{f}.npy"))]
    if not fo:
        print(f"fold {f}: not there yet")
        continue
    o = np.load(fo[0]).astype(np.float64)
    va = np.flatnonzero(folds == f)
    assert o.shape[0] == len(va), (f, o.shape, len(va))
    oof[va] = o.mean(1)
    scores.append(roc_auc_score(y[va], oof[va]))
    Ks.append(o.shape[1])
    if ft:
        tests.append(np.load(ft[0]).astype(np.float64).mean(1))
    print(f"fold {f}: AUC {scores[-1]:.5f} ({o.shape[1]} orders){'' if ft else ' (no test yet)'}  {fo[0]}")
done = ~np.isnan(oof)
if a.preview or not done.all():
    np.save(os.path.join(ROOT, "work/detective_partial_oof.npy"), oof)
    print(f"preview: {int(done.sum())} rows -> work/detective_partial_oof.npy; nothing logged")
    sys.exit(0)
assert len(tests) == 5, "test predictions of all five fold models are needed"
cv = roc_auc_score(y, oof)
from kgkit.experiment import Ledger  # noqa: E402
rec = Ledger().log(
    a.name, cv, fold_scores=scores, model="gpt2_target_last_classifier",
    params={"base": "distilgpt2", "init": "n42 GReaT replica (original rows, label anywhere)", "epochs": 2, "batch": 32,
            "lr": 5e-5, "loss": "2-way at the label position", "orders_oof": Ks, "orders_test": 4, "amp": "float16"},
    features=["all raw columns as GReaT text, random field order, label last"], notes=a.notes,
    oof=oof, test_pred=np.mean(tests, 0), parent=a.parent, runtime_s=round(time.time() - t0, 1),
    tags=["lm", "detective", "gpu"])
print("logged", rec["id"], f"CV {cv:.5f}")
