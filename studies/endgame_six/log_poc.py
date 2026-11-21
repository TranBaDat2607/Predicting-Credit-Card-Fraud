"""Log a fold-0 proof of concept (studies/endgame_six) to the ledger as a screen record.

    python studies/endgame_six/log_poc.py --name <name> --model <family> --spec a.npz[,b.npz ...] \
        --notes "<what + fold-0 stack gain vs 0109>" [--params '{"k": v}']

cv = fold_scores[0] = the candidate's AUC on the fold-0 rows (several .npz: mean logit per row, e.g. seeds).
No OOF/test arrays: a fold-0 screen cannot be blended or compared by `ledger compare`; the comparison of record
is studies/endgame_six/fold0_screen.py (its log is named in the notes).
"""
import argparse, json, os, sys

import numpy as np
from scipy.special import logit
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
from kgkit.experiment import Ledger  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--spec", required=True)
ap.add_argument("--notes", required=True)
ap.add_argument("--params", default="{}")
ap.add_argument("--raw", action="store_true", help="values are scores, not probabilities (no logit)")
a = ap.parse_args()
z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
y = z["y"].astype(int)
acc, cnt = np.zeros(len(y)), np.zeros(len(y))
for p in a.spec.split(","):
    with np.load(p) as d:
        v = d["oof"].astype(np.float64)
        acc[d["idx"]] += v if a.raw else logit(np.clip(v, 1e-7, 1 - 1e-7))
        cnt[d["idx"]] += 1
m = cnt > 0
auc = float(roc_auc_score(y[m], acc[m] / cnt[m]))
rec = Ledger().log(a.name, auc, fold_scores=[auc], model=a.model,
                   params={**json.loads(a.params), "screen": True, "folds_done": [0], "files": a.spec.split(",")},
                   notes=a.notes, tags=["endgame-six", "screen", "poc"], parent="0109_stack-0052-nn3")
print(a.name, rec["id"], f"fold-0 AUC {auc:.5f} on {int(m.sum())} rows")
