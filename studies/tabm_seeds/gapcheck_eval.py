"""Gap check of kernels/tabm_seeds (--gapcheck): seed 42 with the scored fold vs 8192 training rows as pytabkit's
validation set. Is 0108's edge over our seeds an effect of the validation set or a seed draw?

    python -I studies/tabm_seeds/gapcheck_eval.py [--kout data/ext/kout-s6e11-tabm-gapcheck] [--log]

--log records the two runs in the ledger as diagnostics (not members).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = "/home/nammovuivui/playground-series-s6e11"
ap = argparse.ArgumentParser()
ap.add_argument("--kout", default=os.path.join(ROOT, "data/ext/kout-s6e11-tabm-gapcheck"))
ap.add_argument("--log", action="store_true")
a = ap.parse_args()
U = 1e5
y = pd.read_csv(os.path.join(ROOT, "data/train.csv"), usecols=["is_fraud"])["is_fraud"].to_numpy().astype(int)
folds = pd.read_csv(os.path.join(ROOT, "data/folds.csv"))["fold"].to_numpy()
G = np.load(f"{a.kout}/oof_groups.npy", allow_pickle=False).astype(np.float64)
GT = np.load(f"{a.kout}/test_groups.npy", allow_pickle=False).astype(np.float64)
assert G.shape == (2, len(y)) and np.isfinite(G).all() and np.isfinite(GT).all(), G.shape
sc, tr = G                                         # groups [[42, "scored"], [42, "train"]] (summary.json)
pub = np.load(os.path.join(ROOT, "artifacts/0108_pub-yekenot-tabm-ptk/oof.npy")).astype(np.float64)
pubt = np.load(os.path.join(ROOT, "artifacts/0108_pub-yekenot-tabm-ptk/test.npy")).astype(np.float64)
S8 = np.load(os.path.join(ROOT, "data/ext/kout-s6e11-tabm-8seeds/oof_seeds.npy"), allow_pickle=False).astype(np.float64)


def delong_diff(s1, s2, yy):
    """paired DeLong: AUC(s1) - AUC(s2) and its SE on the same rows"""
    pos, neg = yy == 1, yy == 0
    m, n = pos.sum(), neg.sum()
    out = []
    for s in (s1, s2):
        r_all, r_pos, r_neg = rankdata(s), rankdata(s[pos]), rankdata(s[neg])
        v10 = (r_all[pos] - r_pos) / n            # per positive: share of negatives below it
        v01 = 1 - (r_all[neg] - r_neg) / m        # per negative: share of positives above it
        out.append((v10.mean(), v10, v01))
    d = out[0][0] - out[1][0]
    var = np.var(out[0][1] - out[1][1], ddof=1) / m + np.var(out[0][2] - out[1][2], ddof=1) / n
    return d, np.sqrt(var)


print(f"rows {len(y)}, fraud rate {y.mean():.4f}")
print("fold | AUC scored-val  train-val  0108 | scored-train (DeLong SE) | rank corr scored~train  scored~0108  train~0108")
D = []
for k in range(5):
    v = folds == k
    d, se = delong_diff(sc[v], tr[v], y[v])
    D.append(d)
    print(f"  {k}  | {roc_auc_score(y[v], sc[v]):.5f}  {roc_auc_score(y[v], tr[v]):.5f}  {roc_auc_score(y[v], pub[v]):.5f} | "
          f"{d * U:+6.1f}u ({se * U:4.1f}u) | {spearmanr(sc[v], tr[v])[0]:.5f}  {spearmanr(sc[v], pub[v])[0]:.6f}  "
          f"{spearmanr(tr[v], pub[v])[0]:.5f}")
D = np.array(D) * U
print(f"pooled OOF AUC: scored {roc_auc_score(y, sc):.6f}, train {roc_auc_score(y, tr):.6f}, 0108 {roc_auc_score(y, pub):.6f}")
print(f"fold-mean scored - train {D.mean():+.1f}u, fold sd {D.std(ddof=1):.1f}u, {(D > 0).sum()}/5 up")
# seed-to-seed reference: fold-level AUC spread and rank corr among the 8 train-val seeds of the main run
fa = np.array([[roc_auc_score(y[folds == k], S8[i][folds == k]) for k in range(5)] for i in range(8)]) * U
print(f"8 train-val seeds: fold-level AUC sd across seeds {fa.std(0, ddof=1).mean():.1f}u (per fold "
      + " ".join(f"{x:.0f}" for x in fa.std(0, ddof=1)) + f"), pooled OOF AUC sd "
      f"{np.std([roc_auc_score(y, S8[i]) for i in range(8)], ddof=1) * U:.1f}u")
rc = [spearmanr(S8[i][folds == 0], S8[j][folds == 0])[0] for i in range(8) for j in range(i + 1, 8)]
print(f"8 train-val seeds: fold-0 rank corr seed~seed mean {np.mean(rc):.5f} (min {np.min(rc):.5f})")
print(f"seed 42 train-val vs the 8 seeds: pooled AUC {roc_auc_score(y, tr):.5f} vs "
      + " ".join(f"{roc_auc_score(y, S8[i]):.5f}" for i in range(8)))
print(f"test rank corr: scored~train {spearmanr(GT[0], GT[1])[0]:.5f}, scored~0108 {spearmanr(GT[0], pubt)[0]:.6f}, "
      f"train~0108 {spearmanr(GT[1], pubt)[0]:.5f}")
os.makedirs(os.path.join(ROOT, "work/tabm_gap"), exist_ok=True)       # for unseen_gap.py --pair
np.save(os.path.join(ROOT, "work/tabm_gap/s42_scored_oof.npy"), sc)
np.save(os.path.join(ROOT, "work/tabm_gap/s42_train_oof.npy"), tr)

if a.log:
    sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
    from kgkit.experiment import Ledger
    with open(f"{a.kout}/summary.json") as f:
        S = json.load(f)
    assert S["groups"] == [[42, "scored"], [42, "train"]] and not S["smoke"], S["groups"]
    for i, (name, val) in enumerate([("tabm_s42_scoredval", "the scored fold, as in the public run 0108"),
                                     ("tabm_s42_trainval", "8192 rows of the training part, as in 0111")]):
        o = G[i]
        rec = Ledger().log(
            name, float(roc_auc_score(y, o)), fold_scores=[roc_auc_score(y[folds == k], o[folds == k]) for k in range(5)],
            model="pytabkit TabM_D", params=dict(S["params"], seed=42, validation=val, pytabkit=S["versions"]["pytabkit"]),
            notes=(f"gap check (diagnostic, not a member): yekenot's TabM recipe, seed 42, pytabkit's validation set = {val}; "
                   "own Kaggle run tranbadat/s6e11-tabm-gapcheck (2x T4, torch 2.11). Scored-fold run matches 0108 "
                   "(OOF rank corr 0.99993): see studies/tabm_seeds"),
            oof=o, test_pred=GT[i], tags=["gpu", "diagnostic"],
            cmd="python kernels/tabm_seeds/make_kernel.py --user tranbadat --slug s6e11-tabm-gapcheck --args=--gapcheck; "
                "python -m kgkit gpu push kernels/tabm_seeds/s6e11-tabm-gapcheck --hours 0.6; "
                "python -I studies/tabm_seeds/gapcheck_eval.py --log")
        print(f"logged {rec['id']}: CV {rec['cv']:.6f}")
