"""Screen: does value-level signal (exact-value TE, digit-prefix TE, value counts, original-data lookups)
add to a 4-leaf LightGBM on raw features?  2 folds of the frozen split, nested (inner 5-fold) TE.

Run: python studies/eda_deep/screen_value_signal.py > work/logs/screen_value_signal.log
These are screens for the backlog, not ledger experiments: full runs go through /kg-experiment.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

T = "is_fraud"
tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")
og = pd.read_csv("data/original/credit_card_fraud_2026.csv")
fold = pd.read_csv("data/folds.csv").fold.values
y = tr[T].astype(int).values
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
CONT = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
        "velocity_score", "merchant_risk_score"]
INT = ["txn_count_last_24h", "card_age_months", "customer_age", "cvv_retry_count",
       "time_of_day_hour", "day_of_week", "prior_disputes"]
NUM = CONT + INT
for d in (tr, te, og):
    for c in BOOL:
        d[c] = d[c].astype(str).eq("True").astype(np.int8)
for c in CAT:
    cats = pd.CategoricalDtype(sorted(set(tr[c]) | set(te[c]) | set(og[c])))
    for d in (tr, te, og):
        d[c] = d[c].astype(cats)
base = y.mean()

# ---- velocity / risk rounding artifact, conditional on magnitude ----------------------------
print("velocity_score / merchant_risk_score: lift of integer-valued vs .x values within value bins")
for c in ["velocity_score", "merchant_risk_score"]:
    isint = (np.round(tr[c] * 10) % 10 == 0)
    q = pd.qcut(tr[c], 8, duplicates="drop")
    g = pd.DataFrame({"q": q, "i": isint, "y": y}).groupby(["q", "i"], observed=True)["y"].agg(["mean", "size"])
    g["lift"] = (g["mean"] / base).round(2)
    print(c); print(g[["lift", "size"]].unstack("i").to_string())

# ---- original-data lookup signal, univariate ----------------------------------------------
print("\nunivariate AUC of original-data per-value fraud rate (smoothed a=10) mapped onto train:")
for c in NUM:
    g = og.groupby(c)[T].agg(["sum", "count"])
    enc = (g["sum"] + 10 * og[T].mean()) / (g["count"] + 10)
    v = tr[c].map(enc).fillna(og[T].mean())
    print(f"  {c:24s} AUC {roc_auc_score(y, v):.4f}  coverage {tr[c].isin(enc.index).mean():.3f}")


# ---- feature builders (fit on a training index set only) ------------------------------------
def te_fit_map(keys_fit, y_fit, keys_apply, alpha):
    g = pd.DataFrame({"k": keys_fit, "y": y_fit}).groupby("k")["y"].agg(["sum", "count"])
    enc = (g["sum"] + alpha * base) / (g["count"] + alpha)
    return pd.Series(keys_apply).map(enc).fillna(base).values.astype(np.float32)


def nested_te(keys, tr_idx, va_idx, alpha, rng):
    """train rows: inner 5-fold OOF TE; valid rows: TE fit on all train rows."""
    out = np.zeros(len(keys), np.float32)
    inner = rng.integers(0, 5, len(tr_idx))
    kt, yt = keys[tr_idx], y[tr_idx]
    for j in range(5):
        m = inner == j
        out[tr_idx[m]] = te_fit_map(kt[~m], yt[~m], kt[m], alpha)
    out[va_idx] = te_fit_map(kt, yt, keys[va_idx], alpha)
    return out


def digit_keys(v, level):
    """prefix of the value at a resolution: level 0 = integer part, 1 = tenths, 2 = cents."""
    return np.floor(np.round(v * 100) / 10 ** (2 - level)).astype(np.int64)


allX = pd.concat([tr.drop(columns=[T]), te], ignore_index=True)
counts = {c: allX[c].map(allX[c].value_counts()).values[: len(tr)].astype(np.float32) for c in CONT}
orig_maps = {}
for c in NUM:
    g = og.groupby(c)[T].agg(["sum", "count"])
    orig_maps[c] = (tr[c].map((g["sum"] + 10 * og[T].mean()) / (g["count"] + 10)).fillna(og[T].mean()).values,
                    tr[c].map(g["count"]).fillna(0).values)

P = dict(objective="binary", learning_rate=0.08, num_leaves=4, min_child_samples=100,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
         verbose=-1, num_threads=12, seed=42)
TE_COLS = CONT + ["customer_age"]


def build(variant, tr_idx, va_idx):
    X = tr[NUM + CAT + BOOL].copy()
    rng = np.random.default_rng(0)
    if variant in ("exact_te", "all"):
        for c in TE_COLS:
            X[f"te_{c}"] = nested_te(np.round(tr[c].values * 100).astype(np.int64), tr_idx, va_idx, 50, rng)
    if variant in ("digit_te", "all"):
        for c in CONT:
            for lvl in (0, 1, 2):
                X[f"dte{lvl}_{c}"] = nested_te(digit_keys(tr[c].values, lvl), tr_idx, va_idx, 100, rng)
    if variant in ("count", "all"):
        for c in CONT:
            X[f"cnt_{c}"] = counts[c]
    if variant in ("orig", "all"):
        for c in NUM:
            X[f"orte_{c}"], X[f"orcnt_{c}"] = orig_maps[c]
    return X


variants = ["raw", "exact_te", "digit_te", "count", "orig", "all"]
res = {v: [] for v in variants}
for k in (0, 1):
    va = np.where(fold == k)[0]; tri = np.where(fold != k)[0]
    for v in variants:
        X = build(v, tri, va)
        b = lgb.train(P, lgb.Dataset(X.iloc[tri], y[tri]), 5000,
                      valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        p = b.predict(X.iloc[va], num_iteration=b.best_iteration)
        res[v].append(roc_auc_score(y[va], p))
        print(f"fold {k} {v:9s} AUC {res[v][-1]:.5f}  iters {b.best_iteration}"
              f"  delta vs raw {res[v][-1] - res['raw'][-1]:+.5f}", flush=True)
        if v == "all":
            imp = pd.Series(b.feature_importance("gain"), X.columns).sort_values(ascending=False)
            print("   top gain:", ", ".join(f"{i}:{g/imp.sum():.3f}" for i, g in imp.head(15).items()))

print("\nmean over 2 folds, delta vs raw (paired):")
for v in variants:
    d = np.array(res[v]) - np.array(res["raw"])
    print(f"  {v:9s} {np.mean(res[v]):.5f}  delta {d.mean():+.5f}  per-fold {np.round(d, 5).tolist()}")
