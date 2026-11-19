"""Log the generator-LM screen arms (folds 0-1 only) to the ledger as screen records.

    python studies/lm_generator/log_screens.py s42=<dir> m42=<dir> n42=<dir> --notes-file <json {tag: note}>

cv = AUC pooled over the folds the run has (log-odds = logsumexp over the K=10 orders under y=1 minus y=0 plus the
training part's prior log-odds), fold_scores = per-fold AUCs. No OOF/test arrays are stored: a two-fold screen cannot
be blended or compared by `ledger compare`. The comparison of record is probe_member.py (README.md, log
work/logs/probe_<tag>.log).
"""
import argparse, glob, json, os, re, sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
from kgkit.experiment import Ledger  # noqa: E402

ARCH = {"s42": "gpt2 (small, 124M)", "m42": "gpt2-medium (355M)", "n42": "distilgpt2 (82M), natural-text rows"}

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--notes-file", required=True)
a = ap.parse_args()
notes = json.load(open(a.notes_file))
y = pd.read_csv("data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy().astype(int)
folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
for spec in a.runs:
    tag, path = spec.split("=", 1)
    lo, scores, done = np.full(len(y), np.nan), [], []
    for p in sorted(glob.glob(os.path.join(path, "oof_*.npy"))):
        f = int(re.search(r"oof_(\d+)\.npy$", p).group(1))
        ll = np.load(p).astype(np.float64)
        va = np.flatnonzero(folds == f)
        assert ll.shape == (len(va), ll.shape[1], 2), (p, ll.shape)
        prior = y[folds != f].mean()
        lo[va] = (np.logaddexp.reduce(ll[:, :, 1], 1) - np.logaddexp.reduce(ll[:, :, 0], 1)
                  + np.log(prior / (1 - prior)))
        scores.append(roc_auc_score(y[va], lo[va]))
        done.append(f)
    m = ~np.isnan(lo)
    rec = Ledger().log(
        f"lm_screen_{tag}", roc_auc_score(y[m], lo[m]), fold_scores=scores, model="gpt2_target_first_lm",
        params={"arm": tag, "backbone": ARCH.get(tag, tag), "seed": 42, "epochs": 8, "batch": 32, "lr": 5e-5,
                "amp": "float16", "orders_oof": 10, "folds_done": done, "screen": True,
                "source": "third_party/megayak_lm/lm_member.py (CC0), patched", "run_dir": path},
        features=["all raw columns, label first, random column order"], notes=notes[tag],
        tags=["lm", "gpu", "screen"])
    print(tag, rec["id"], f"cv(folds {done}) {rec['cv']:.5f}", [round(s, 5) for s in scores])
