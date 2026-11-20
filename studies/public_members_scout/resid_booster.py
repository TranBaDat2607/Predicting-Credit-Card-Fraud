"""Is any signal left in the raw features that a final stack does not capture? Residual booster, nested.

    python studies/public_members_scout/resid_booster.py [--base 0052_strat-full-cbag] [--leaves 7] [--lr 0.02] [--min-leaf 400]

Outer fold k (our folds): the base's OOF score is mapped to a logit by a 1-D logistic fit on the training folds; a
LightGBM booster starts from that logit (init_score) and fits only corrections from the raw view: the 24 columns,
label-free value counts over train + test for the six high-cardinality floats, the written decimals (cents of the
2-decimal floats, last digit of the 1-decimal scores, number of decimals as written in the CSV), and the base logit
itself as a feature. Early stopping on a stratified 15% slice of the training folds, never on fold k. Score fold k with
init + booster and compare with the base on the same rows (paired DeLong).
"""
import argparse, os, sys, time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = "/home/nammovuivui/playground-series-s6e11"
sys.path.insert(0, os.path.join(ROOT, "studies/lm_generator"))
from probe_member import paired  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="0052_strat-full-cbag")
ap.add_argument("--leaves", type=int, default=7)
ap.add_argument("--lr", type=float, default=0.02)
ap.add_argument("--min-leaf", type=int, default=400)
ap.add_argument("--no-score-feature", action="store_true")
a = ap.parse_args()

NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"]
F2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]   # 2-decimal floats
F1 = ["velocity_score", "merchant_risk_score"]                                                 # 1-decimal scores

tr_s = pd.read_csv(os.path.join(ROOT, "data/train.csv"), dtype=str)
te_s = pd.read_csv(os.path.join(ROOT, "data/test.csv"), dtype=str)
n = len(tr_s)
both = pd.concat([tr_s.drop(columns=["is_fraud"]), te_s], ignore_index=True)
y = tr_s["is_fraud"].astype(float).astype(int).to_numpy()
folds = pd.read_csv(os.path.join(ROOT, "data/folds.csv"))["fold"].to_numpy()

feat = pd.DataFrame(index=range(n))
for c in NUM:
    feat[c] = tr_s[c].astype(float)
for c in CAT:
    feat[c] = pd.Categorical(tr_s[c]).codes
for c in BOOL:
    feat[c] = tr_s[c].str.lower().isin(["true", "1", "1.0"]).astype(int)
for c in F2 + F1:
    cnt = both[c].map(both[c].value_counts())                     # label-free, train + test, exact text
    feat[f"cnt_{c}"] = np.log(cnt.iloc[:n].to_numpy().astype(float))
    s = tr_s[c]
    dec = s.str.partition(".")[2]
    feat[f"ndec_{c}"] = dec.str.len().to_numpy()
    if c in F2:
        feat[f"cents_{c}"] = pd.to_numeric(dec.str.ljust(2, "0").str[:2], errors="coerce").fillna(-1).to_numpy()
    else:
        feat[f"last_{c}"] = pd.to_numeric(dec.str[:1], errors="coerce").fillna(-1).to_numpy()
base = np.load(os.path.join(ROOT, "artifacts", a.base, "oof.npy")).astype(np.float64)
print(f"base {a.base}; features {feat.shape[1]} (+ base logit as a feature: {not a.no_score_feature}); "
      f"leaves {a.leaves}, lr {a.lr}, min leaf {a.min_leaf}", flush=True)

params = dict(objective="binary", learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_leaf,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255,
              metric="auc", verbose=-1, num_threads=8, seed=0)
d, var, rounds = [], 0.0, []
for k in range(5):
    t0 = time.time()
    trn, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(base[trn, None], y[trn])
    lo = cal.decision_function(base[:, None])                     # base logit, calibrated on the training folds
    X = feat.copy()
    if not a.no_score_feature:
        X["base_logit"] = lo
    sss = StratifiedShuffleSplit(1, test_size=0.15, random_state=k)
    fit_i, stop_i = next(sss.split(np.zeros(len(trn)), y[trn]))
    fit_i, stop_i = trn[fit_i], trn[stop_i]
    dfit = lgb.Dataset(X.iloc[fit_i], y[fit_i], init_score=lo[fit_i], categorical_feature=CAT, free_raw_data=False)
    dstop = lgb.Dataset(X.iloc[stop_i], y[stop_i], init_score=lo[stop_i], categorical_feature=CAT, reference=dfit)
    bst = lgb.train(params, dfit, num_boost_round=4000, valid_sets=[dstop],
                    callbacks=[lgb.early_stopping(200, verbose=False)])
    corr = bst.predict(X.iloc[va], num_iteration=bst.best_iteration, raw_score=True)
    s_new = lo[va] + corr
    dk, sek = paired(y[va], s_new, base[va])
    d.append(dk); var += sek ** 2; rounds.append(bst.best_iteration)
    imp = pd.Series(bst.feature_importance("gain", iteration=bst.best_iteration), index=X.columns)
    top = imp.sort_values(ascending=False).head(5)
    print(f"fold {k}: {bst.best_iteration} trees (inner-slice AUC {bst.best_score['valid_0']['auc']:.5f}); held-out "
          f"{dk * 1e5:+.2f} +/- {sek * 1e5:.2f}u; top gain: " + ", ".join(f"{i} {v:.0f}" for i, v in top.items())
          + f"  ({time.time() - t0:.0f}s)", flush=True)
d = np.array(d)
print(f"RESULT {a.base} leaves {a.leaves}: residual booster vs base {d.mean() * 1e5:+.2f} +/- {np.sqrt(var) / 5 * 1e5:.2f}u, "
      f"{(d > 0).sum()}/5 up, per fold " + " ".join(f"{x * 1e5:+.1f}" for x in d) + f"; trees {rounds}")
