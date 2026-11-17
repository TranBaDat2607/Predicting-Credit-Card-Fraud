"""Log a seed bag of src/train_rtd.py Kaggle outputs (oof_s*.npy / test_s*.npy logits) as one ledger member.

    python src/assemble_rtd.py --dir data/ext/kout-s6e11-rtd-a --name rtd_d256_p180_ft4 --notes '...'
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
from kgkit.experiment import Ledger

ap = argparse.ArgumentParser()
ap.add_argument("--dir", nargs="+", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--parent", default=None)
ap.add_argument("--notes", default="")
a = ap.parse_args()

y = pd.read_csv("data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy()
fold = pd.read_csv("data/folds.csv")["fold"].to_numpy()
oofs, tests, metas = [], [], []
for d in a.dir:
    for f in sorted(glob.glob(os.path.join(d, "oof_s*.npy"))):
        s = f.split("oof_s")[-1][:-4]
        oofs.append(np.load(f)); tests.append(np.load(os.path.join(d, f"test_s{s}.npy")))
        metas.append(json.load(open(os.path.join(d, f"meta_s{s}.json"))))
        print(f"seed {s}: OOF {roc_auc_score(y, oofs[-1]):.5f}")
oof, test = np.mean(oofs, 0), np.mean(tests, 0)
assert len(oof) == len(y) and not np.isnan(oof).any()
scores = [roc_auc_score(y[fold == k], oof[fold == k]) for k in range(5)]
cv = roc_auc_score(y, oof)
print(f"[{a.name}] bag of {len(oofs)}: CV {cv:.5f} | folds " + " ".join(f"{s:.5f}" for s in scores))
p = {k: v for k, v in metas[0]["args"].items() if k not in ("data", "out", "seed", "device", "init", "folds", "max_rows")}
p.update(seeds=[m["seed"] for m in metas], pretrain_epochs=[m.get("pretrain_epochs") for m in metas])
rec = Ledger().log(a.name, cv, fold_scores=scores, model="rtd_transformer", oof=oof, test_pred=test, params=p,
                   features=["24 column tokens"], notes=a.notes, parent=a.parent, tags=["rtd", "pretrained"])
print("logged", rec["id"])
