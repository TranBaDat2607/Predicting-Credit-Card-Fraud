"""Is our TabM's single-seed gap to 0108 concentrated on OOF rows whose category values are unseen in the training part?
(pytabkit fits its category vocabulary on train + validation rows: the public run passed the scored fold as validation.)

    python -I studies/tabm_seeds/unseen_gap.py [--pair]   # --pair: the gap check's seed-42 runs (gapcheck_eval.py first)
"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = "/home/nammovuivui/playground-series-s6e11"
tr = pd.read_csv(f"{R}/data/train.csv")
y = tr["is_fraud"].to_numpy().astype(int)
folds = pd.read_csv(f"{R}/data/folds.csv")["fold"].to_numpy()
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
keys = {f"{c} int": np.floor(tr[c]) for c in NUM}
for c in ["amount_usd", "hours_since_last_txn", "velocity_score", "distance_from_home_km"]:
    keys[f"{c} dec"] = (tr[c] % 1).round(2).astype("float32")
keys["cross mc|ct|txn"] = tr["merchant_category"] + "_" + tr["card_type"] + "_" + tr["txn_count_last_24h"].astype(str)
keys["cross mc|age"] = tr["merchant_category"] + "_" + tr["customer_age"].astype(str)
unseen = np.zeros(len(y), int)
print("share of OOF rows whose value is unseen in their fold's training part:")
for name, v in keys.items():
    codes = pd.factorize(v)[0]
    u = np.zeros(len(y), bool)
    for k in range(5):
        seen = np.zeros(codes.max() + 1, bool); seen[codes[folds != k]] = True
        m = folds == k; u[m] = ~seen[codes[m]]
    unseen += u
    if u.mean() > 0.001:
        print(f"  {name:28s} {u.mean():.4f}")
lg = lambda p: np.log(np.clip(p, 1e-7, 1)) - np.log(np.clip(1 - p, 1e-7, 1))
O = np.load(f"{R}/data/ext/kout-s6e11-tabm-8seeds/oof_seeds.npy")
ref = np.load(f"{R}/artifacts/0108_pub-yekenot-tabm-ptk/oof.npy").astype(float)
grp = {"all values seen": unseen == 0, ">= 1 unseen value": unseen >= 1}
print(f"rows with >= 1 unseen value: {(unseen >= 1).mean():.4f}")
for g, m in grp.items():
    a_ref = roc_auc_score(y[m], ref[m]); a_s = [roc_auc_score(y[m], o[m]) for o in O]
    d = (lg(O[:, m]) - lg(ref[m])).mean(1)
    print(f"{g:20s} n {m.sum():6d} fraud {y[m].mean():.4f} | AUC 0108 {a_ref:.5f}, our seeds mean {np.mean(a_s):.5f} "
          f"(gap {1e5 * (np.mean(a_s) - a_ref):+.0f}u) | mean logit ours - 0108 {d.mean():+.3f}")
# global AUC if our seeds took 0108's predictions on the all-seen rows (rank-mixed via logits)
m = unseen >= 1
mix = [np.where(m, lg(o), lg(ref)) for o in O]
print(f"global AUC: 0108 {roc_auc_score(y, ref):.5f} | ours {np.mean([roc_auc_score(y, o) for o in O]):.5f} | "
      f"ours on unseen rows + 0108 elsewhere {np.mean([roc_auc_score(y, v) for v in mix]):.5f}")

if "--pair" in sys.argv:   # the gap check: seed 42 with the scored fold vs training rows as validation
    sc = np.load(f"{R}/work/tabm_gap/s42_scored_oof.npy"); trn = np.load(f"{R}/work/tabm_gap/s42_train_oof.npy")
    print("seed 42: scored fold vs training rows as validation, by whether the OOF row has a value unseen in training")
    for g, m in grp.items():
        fd = [roc_auc_score(y[m & (folds == k)], sc[m & (folds == k)]) - roc_auc_score(y[m & (folds == k)], trn[m & (folds == k)])
              for k in range(5)]
        print(f"  {g:18s} rows {m.mean():.4f} | AUC scored {roc_auc_score(y[m], sc[m]):.5f}, train {roc_auc_score(y[m], trn[m]):.5f} "
              f"| per fold scored - train " + " ".join(f"{1e5 * d:+.0f}" for d in fd) + f"u (mean {1e5 * np.mean(fd):+.1f}u)")
