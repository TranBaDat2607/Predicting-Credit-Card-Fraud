"""Build the 8-seed TabM member from the Kaggle run of kernels/tabm_seeds (and its seed-curve variants); optionally
log it in the ledger.

    python studies/tabm_seeds/build_member.py [--kout data/ext/kout-s6e11-tabm-8seeds] [--log [--member tabm1]]

The member was fixed before the run's results were seen: tabm8 = per-row mean over the 8 seeds of logit(p), the same
for OOF and test. The variants serve only the seed curve and are not candidates for the final stack: tabm1 (seed 0),
tabm2 (seeds 0-1), tabm4 (seeds 0-3), and tabm9 (the 8 seeds plus 0108, the public seed-42 run, whose OOF rows were
encoded with the scored fold in its category vocabulary).
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = "/home/nammovuivui/playground-series-s6e11"
ap = argparse.ArgumentParser()
ap.add_argument("--kout", default=os.path.join(ROOT, "data/ext/kout-s6e11-tabm-8seeds"))
ap.add_argument("--log", action="store_true", help="log the member in the ledger (decide it after the probe)")
ap.add_argument("--member", default="tabm8", help="tabm8 (the pre-registered member) or a variant, e.g. tabm1")
a = ap.parse_args()

O = np.load(f"{a.kout}/oof_seeds.npy", allow_pickle=False)
T = np.load(f"{a.kout}/test_seeds.npy", allow_pickle=False)
with open(f"{a.kout}/summary.json") as f:
    S = json.load(f)
y = pd.read_csv(os.path.join(ROOT, "data/train.csv"), usecols=["is_fraud"])["is_fraud"].to_numpy().astype(int)
folds = pd.read_csv(os.path.join(ROOT, "data/folds.csv"))["fold"].to_numpy()
assert O.shape == (8, len(y)) and T.shape[0] == 8 and np.isfinite(O).all() and np.isfinite(T).all(), (O.shape, T.shape)
assert S["seeds"] == list(range(8)) and not S["smoke"], S["seeds"]
lg = lambda p: np.log(np.clip(p, 1e-7, 1)) - np.log(np.clip(1 - p, 1e-7, 1))
fold_auc = lambda s: [roc_auc_score(y[folds == k], s[folds == k]) for k in range(5)]
LO, LT = lg(O), lg(T)

print(f"run: {S['minutes']} min on {S['gpus']}, versions {S['versions']}")
print("per seed: OOF AUC | fold AUCs")
for i in range(8):
    print(f"  seed {i}: {roc_auc_score(y, O[i]):.5f} | " + " ".join(f"{v:.5f}" for v in fold_auc(O[i])))
r = spearmanr(O, axis=1)[0]
print(f"seed-to-seed rank correlation (OOF): mean {r[np.triu_indices(8, 1)].mean():.4f}, "
      f"min {r[np.triu_indices(8, 1)].min():.4f}")

ref = np.load(os.path.join(ROOT, "artifacts/0108_pub-yekenot-tabm-ptk/oof.npy")).astype(np.float64)
reft = np.load(os.path.join(ROOT, "artifacts/0108_pub-yekenot-tabm-ptk/test.npy")).astype(np.float64)
M = {"tabm1": (LO[:1].mean(0), LT[:1].mean(0)), "tabm2": (LO[:2].mean(0), LT[:2].mean(0)),
     "tabm4": (LO[:4].mean(0), LT[:4].mean(0)), "tabm8": (LO.mean(0), LT.mean(0)),
     "tabm9": ((LO.sum(0) + lg(ref)) / 9, (LT.sum(0) + lg(reft)) / 9)}
SEEDS_OF = {"tabm1": [0], "tabm2": [0, 1], "tabm4": [0, 1, 2, 3], "tabm8": list(range(8)), "tabm9": list(range(8)) + [42]}
os.makedirs(f"{a.kout}/members", exist_ok=True)
print("members (mean of logits): OOF AUC | fold AUCs | rank corr with 0108 OOF, test")
for name, (o, t) in M.items():
    np.save(f"{a.kout}/members/{name}_oof.npy", o)
    np.save(f"{a.kout}/members/{name}_test.npy", t)
    print(f"  {name}: {roc_auc_score(y, o):.5f} | " + " ".join(f"{v:.5f}" for v in fold_auc(o))
          + f" | {spearmanr(o, ref)[0]:.4f}, {spearmanr(t, reft)[0]:.4f}")
print(f"  0108 (public seed 42): {roc_auc_score(y, ref):.5f} | " + " ".join(f"{v:.5f}" for v in fold_auc(ref)))

if a.log:
    sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
    from kgkit.experiment import Ledger
    o, t = M[a.member]
    sig = lambda v: 1 / (1 + np.exp(-v))
    rec = Ledger().log(
        f"{a.member}_own", float(roc_auc_score(y, o)), fold_scores=fold_auc(o), model="pytabkit TabM_D",
        params=dict(S["params"], seeds=SEEDS_OF[a.member], member=f"mean of logit(p) over seeds {SEEDS_OF[a.member]}",
                    n_val_rows_from_training_part=S["n_val_rows_from_training_part"], pytabkit=S["versions"]["pytabkit"]),
        notes=(f"{a.member} = seeds {SEEDS_OF[a.member]} of the own Kaggle run (tranbadat/s6e11-tabm-8seeds, 2x T4): "
               "yekenot's TabM recipe (0108) with 8 seeds, a fixed "
               "1 epoch, the scored fold never passed to fit() (pytabkit's required validation set = rows of the "
               "training part), TE of the 2 crosses cross-fitted inside the training part; folds checked by sha256"),
        oof=sig(o), test_pred=sig(t), tags=["gpu", "member"],
        cmd="python kernels/tabm_seeds/make_kernel.py --user tranbadat; python -m kgkit gpu push "
            f"kernels/tabm_seeds/s6e11-tabm-8seeds --hours 1.4; python studies/tabm_seeds/build_member.py --log --member {a.member}")
    print(f"logged {rec['id']}: CV {rec['cv']:.5f}")
