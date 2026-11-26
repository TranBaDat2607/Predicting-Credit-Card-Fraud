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
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))

ap = argparse.ArgumentParser()
ap.add_argument("--dirs", action="append", required=True, help="glob(s) of det/ output folders")
ap.add_argument("--name", default="detective")
ap.add_argument("--parent", default="0109_stack-0052-nn3")
ap.add_argument("--notes", default="")
ap.add_argument("--preview", action="store_true")
ap.add_argument("--out", default="work/detective_partial_oof.npy", help="--preview file (NaN outside the folds present)")
ap.add_argument("--loss", default="two_way", choices=["two_way", "any"], help="how the fold models were trained (for the record)")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--K", type=int, default=0, help="OOF orders per row (default: the fewest any fold has)")
ap.add_argument("--readout", default="last", choices=["last", "tf"], help="last: label-last log-odds (oof_<f>.npy); tf: the "
                "label-first readout of a --loss any model (tf_oof_<f>.npy [rows, K, 2]), log-sum-exp over orders per label")
ap.add_argument("--seed", type=int, default=42, help="training seed of the fold models (for the record)")
ap.add_argument("--unlab", type=float, default=0.0, help="share of the unlabeled held-out + test rows each epoch saw, "
                "written without the label field (train_detective.py --unlab; for the record)")
ap.add_argument("--fill-test", action="store_true", help="allow one fold model without a test readout (cut by the "
                "session cap): the test prediction is then the mean of the other four fold models; recorded in params")
a = ap.parse_args()
t0 = time.time()
y = pd.read_csv(os.path.join(ROOT, "data/train.csv"), usecols=["is_fraud"]).is_fraud.to_numpy().astype(int)
folds = pd.read_csv(os.path.join(ROOT, "data/folds.csv"))["fold"].to_numpy()
dirs = sorted({d for pat in a.dirs for d in glob.glob(pat)})
oof = np.full(len(y), np.nan)
tests, scores, Ks, test_folds = [], [], [], []
def orders(kind, f):
    """the main pass, then extra passes (<kind>_<f>_s<seed>.npy) in seed order; one file per name across dirs"""
    names = {}
    for d in dirs:
        for p in [os.path.join(d, f"{kind}_{f}.npy")] + sorted(glob.glob(os.path.join(d, f"{kind}_{f}_s*.npy")),
                                                               key=lambda q: int(q.rsplit("_s", 1)[1][:-4])):
            if os.path.exists(p):
                names.setdefault(os.path.basename(p), p)
    if f"{kind}_{f}.npy" not in names:
        return None
    first = names.pop(f"{kind}_{f}.npy")
    return np.concatenate([np.load(first).astype(np.float64)] + [np.load(p).astype(np.float64) for p in names.values()], 1)


pre = "tf_" if a.readout == "tf" else ""
raw = {f: (orders(pre + "oof", f), orders(pre + "test", f)) for f in range(5)}
def agg(x, k):
    """per-row score from the first k orders"""
    x = x[:, :k]
    if x.ndim == 3:
        return logsumexp(x[:, :, 1], 1) - logsumexp(x[:, :, 0], 1)
    return x.mean(1)


Kmin = min([o.shape[1] for o, _ in raw.values() if o is not None] or [0])
K = a.K or Kmin
Kt = min([t.shape[1] for _, t in raw.values() if t is not None] or [0])
for f in range(5):
    o, t = raw[f]
    if o is None:
        print(f"fold {f}: not there yet")
        continue
    va = np.flatnonzero(folds == f)
    assert o.shape[0] == len(va), (f, o.shape, len(va))
    oof[va] = agg(o, K)
    scores.append(roc_auc_score(y[va], oof[va]))
    Ks.append(min(K, o.shape[1]))
    curve = " ".join(f"K{k} {roc_auc_score(y[va], agg(o, k)):.5f}" for k in (1, 2, 4, 8, 16, 32) if k <= o.shape[1])
    if t is not None:
        tests.append(agg(t, Kt))
        test_folds.append(f)
    print(f"fold {f}: AUC {scores[-1]:.5f} (first {Ks[-1]} of {o.shape[1]} orders; {curve}){'' if t is not None else ' (no test yet)'}")
done = ~np.isnan(oof)
if a.preview or not done.all():
    np.save(os.path.join(ROOT, a.out), oof)
    print(f"preview: {int(done.sum())} rows -> {a.out}; nothing logged")
    sys.exit(0)
assert len(tests) == 5 or (a.fill_test and len(tests) == 4), \
    f"test predictions of all five fold models are needed (have folds {test_folds}; --fill-test allows one missing)"
if len(tests) == 4:
    print(f"--fill-test: no test readout for fold {sorted(set(range(5)) - set(test_folds))}; test = mean of folds {test_folds}")
cv = roc_auc_score(y, oof)
from kgkit.experiment import Ledger  # noqa: E402
rec = Ledger().log(
    a.name, cv, fold_scores=scores,
    model="gpt2_target_last_classifier" if a.loss == "two_way" else f"gpt2_great_any_lm_{a.readout}",
    params={"base": "distilgpt2", "init": "n42 GReaT replica (original rows, label anywhere)", "epochs": a.epochs, "batch": 32,
            "lr": 5e-5, "loss": "2-way at the label position" if a.loss == "two_way" else "be_great LM loss, label anywhere",
            "readout": "label last (log-odds)" if a.readout == "last" else "label first (LSE over orders per label)",
            "orders_oof": Ks, "orders_test": Kt, "amp": "float16", "seed": a.seed,
            **({"unlab": a.unlab} if a.unlab else {}), **({"test_folds": test_folds} if len(tests) < 5 else {})},
    features=["all raw columns as GReaT text, random field order"], notes=a.notes,
    oof=oof, test_pred=np.mean(tests, 0), parent=a.parent, runtime_s=round(time.time() - t0, 1),
    tags=["lm", "detective", "gpu"])
print("logged", rec["id"], f"CV {cv:.5f}")
