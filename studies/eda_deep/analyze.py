"""Deep EDA for S6E11: what signal exists beyond a plain GBDT on raw features.

Run: python studies/eda_deep/analyze.py > work/logs/eda_deep.log
Sections:
  A  id / order leak check
  B  per-feature shape: raw-value AUC vs in-fold exact-value TE AUC (non-smooth signal)
  C  digit / rounding artifacts in continuous columns
  D  original dataset vs synthetic (coverage, label rule transfer)
  E  additivity: depth-1 GAM LightGBM vs 4-leaf LightGBM (2 folds)
  F  errors of the accepted baseline 0003 (where the AUC is lost)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

pd.set_option("display.width", 200)
T = "is_fraud"
tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")
og = pd.read_csv("data/original/credit_card_fraud_2026.csv")
folds = pd.read_csv("data/folds.csv")
assert (folds.id.values == tr.id.values).all()
fold = folds.fold.values
y = tr[T].astype(int).values

CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
CONT = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
        "velocity_score", "merchant_risk_score"]
INT = ["txn_count_last_24h", "card_age_months", "customer_age", "cvv_retry_count",
       "time_of_day_hour", "day_of_week", "prior_disputes"]
FEATS = CONT + INT + CAT + BOOL
for d in (tr, te, og):
    for c in BOOL:
        d[c] = d[c].astype(str).eq("True").astype(int)


def auc(a, b):
    return roc_auc_score(a, b)


def oof_te(col_tr, alpha=20, prior=None):
    """in-fold smoothed mean target encoding (frozen folds)."""
    prior = y.mean() if prior is None else prior
    out = np.zeros(len(col_tr))
    s = pd.Series(col_tr)
    for k in np.unique(fold):
        m = fold == k
        g = pd.DataFrame({"v": s[~m].values, "y": y[~m]}).groupby("v")["y"].agg(["sum", "count"])
        enc = (g["sum"] + alpha * prior) / (g["count"] + alpha)
        out[m] = s[m].map(enc).fillna(prior).values
    return out


print("=" * 80, "\nA. id / order")
print("AUC(id) =", round(auc(y, tr.id), 4))
blk = pd.Series(y).groupby(np.arange(len(y)) // 70000).mean()
print("fraud rate per 70k id block:", blk.round(4).tolist())

print("=" * 80, "\nB. per-feature: raw AUC (|.-.5|), exact-value TE AUC, n_unique, test-unseen share")
rows = []
for c in FEATS:
    raw = np.nan if c in CAT else auc(y, tr[c])
    teauc = auc(y, oof_te(tr[c].values))
    unseen = (~te[c].isin(set(tr[c]))).mean()
    rows.append((c, tr[c].nunique(), raw if np.isnan(raw) else max(raw, 1 - raw), teauc, unseen))
B = pd.DataFrame(rows, columns=["feat", "nuniq", "raw_auc", "te_auc", "test_unseen"])
B["te_minus_raw"] = B.te_auc - B.raw_auc
print(B.sort_values("te_auc", ascending=False).round(4).to_string(index=False))

print("\nB2. binned fraud rate (deciles) for continuous features (x base rate)")
base = y.mean()
for c in CONT + ["txn_count_last_24h", "customer_age", "card_age_months"]:
    q = pd.qcut(tr[c], 10, duplicates="drop")
    r = pd.Series(y).groupby(q.values, observed=True).mean() / base
    print(f"{c:24s}", " ".join(f"{v:5.2f}" for v in r.values))
for c in ["cvv_retry_count", "prior_disputes", "time_of_day_hour", "day_of_week"] + CAT + BOOL:
    g = pd.DataFrame({"v": tr[c], "y": y}).groupby("v")["y"].agg(["mean", "size"])
    g["lift"] = g["mean"] / base
    print(f"\n{c}:", ", ".join(f"{k}={l:.2f}x(n={n})" for k, l, n in zip(g.index, g.lift, g["size"])))

print("=" * 80, "\nC. digit / rounding artifacts (continuous)")
for c in CONT:
    v = tr[c].values
    cents = np.round(v * 100).astype(np.int64) % 100
    last = np.round(v * 100).astype(np.int64) % 10
    tenth = (np.round(v * 100).astype(np.int64) // 10) % 10
    ndec = np.where(cents == 0, 0, np.where(last == 0, 1, 2))
    vc = pd.Series(v).map(pd.Series(v).value_counts())
    df = pd.DataFrame({"y": y, "ndec": ndec, "last": last, "tenth": tenth})
    nd = df.groupby("ndec")["y"].agg(["mean", "size"])
    print(f"\n{c}: ndec share {dict((nd['size']/len(v)).round(3))}, lift {dict((nd['mean']/base).round(2))}")
    print(f"  last-digit lift: {(df.groupby('last')['y'].mean()/base).round(2).tolist()}")
    print(f"  AUC TE(last digit)={auc(y, oof_te(last)):.4f}  TE(cents)={auc(y, oof_te(cents)):.4f}"
          f"  TE(ndec)={auc(y, oof_te(ndec)):.4f}  AUC(count of exact value)={max(auc(y, vc), 1-auc(y, vc)):.4f}")
    # does the value exist in the original data?
    ino = np.isin(v, og[c].values)
    print(f"  share of train values present in original: {ino.mean():.3f}; fraud lift in/out:"
          f" {y[ino].mean()/base:.2f} / {y[~ino].mean()/base:.2f}")

print("=" * 80, "\nD. original dataset")
print("original:", og.shape, "fraud rate", round(og[T].mean(), 4), "| synthetic", round(base, 4))
key = FEATS
sk = tr[key].astype(str).agg("|".join, axis=1)
ok = og[key].astype(str).agg("|".join, axis=1)
print("train rows identical to an original row:", sk.isin(set(ok)).sum())
for c in CONT + INT:
    print(f"  {c:24s} mean syn {tr[c].mean():9.2f} orig {og[c].mean():9.2f} | std {tr[c].std():9.2f} {og[c].std():9.2f}")
# label-rule transfer
Xo = og[FEATS].copy(); Xs = tr[FEATS].copy()
for c in CAT:
    cats = pd.CategoricalDtype(sorted(set(tr[c]) | set(og[c])))
    Xo[c] = Xo[c].astype(cats); Xs[c] = Xs[c].astype(cats)
p = dict(objective="binary", learning_rate=0.05, num_leaves=4, min_child_samples=50, verbose=-1, n_jobs=12)
mo = lgb.train(p, lgb.Dataset(Xo, og[T]), 600)
print("model trained on ORIGINAL -> AUC on synthetic train:", round(auc(y, mo.predict(Xs)), 4))
ms = lgb.train(p, lgb.Dataset(Xs, y), 800)
print("model trained on SYNTHETIC -> AUC on original:", round(auc(og[T], ms.predict(Xo)), 4))

print("=" * 80, "\nE. additivity: depth-1 (GAM) vs 4 leaves, folds 0-1")
for k in (0, 1):
    m = fold == k
    res = []
    for nl, md in ((2, 1), (4, -1)):
        pp = dict(p, num_leaves=nl, max_depth=md, learning_rate=0.08)
        b = lgb.train(pp, lgb.Dataset(Xs[~m], y[~m]), 3000, valid_sets=[lgb.Dataset(Xs[m], y[m])],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        res.append(auc(y[m], b.predict(Xs[m], num_iteration=b.best_iteration)))
    print(f"fold {k}: GAM {res[0]:.5f}  leaves4 {res[1]:.5f}  gap {res[1]-res[0]:+.5f}")

print("=" * 80, "\nF. baseline 0003 errors")
oof = np.load("artifacts/0003_lgbm-leaves4/oof.npy")
print("OOF AUC", round(auc(y, oof), 5))
r = pd.Series(oof).rank(pct=True).values
print("positives by OOF rank pct: <50%:", round((r[y == 1] < .5).mean(), 3),
      " <80%:", round((r[y == 1] < .8).mean(), 3), " >95%:", round((r[y == 1] > .95).mean(), 3))
# per-segment AUC
for c in ["cvv_retry_count", "auth_method", "channel", "is_new_merchant", "merchant_category"]:
    s = []
    for v, g in pd.DataFrame({"v": tr[c], "y": y, "p": oof}).groupby("v"):
        if g.y.nunique() == 2 and g.y.sum() >= 30:
            s.append(f"{v}:{auc(g.y, g.p):.3f}(+{g.y.sum()})")
    print(f"within-{c} AUC:", ", ".join(s))
# hidden positives: frauds the model ranks lowest - what do they look like?
lo = (y == 1) & (r < 0.3)
print(f"\n'invisible' frauds (OOF rank<30%): {lo.sum()} of {y.sum()} ({lo.sum()/y.sum():.1%})")
cmp = pd.DataFrame({"invisible_fraud": tr.loc[lo, CONT + INT + BOOL].mean(),
                    "other_fraud": tr.loc[(y == 1) & ~lo, CONT + INT + BOOL].mean(),
                    "legit": tr.loc[y == 0, CONT + INT + BOOL].mean()})
print(cmp.round(3).to_string())
