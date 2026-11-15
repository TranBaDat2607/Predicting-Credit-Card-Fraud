"""Masked-feature reconstruction features (label-free, MLM-style), shared by src/train_gbdt.py --mask-recon and
studies/masking/probe.py.

    python src/mask_recon.py          # writes data/features/mask_recon.parquet (train rows, then test rows)

For each numeric column c: hide c, predict it from every other column (numeric, categorical, boolean) with LightGBM
fitted on train+test rows, 2-fold cross-fit over all rows with a fixed random half split (seed 0), so no row's own
value is ever used to predict it. Features: the standardised residual (x - xhat) / sd(x) and its absolute value.
No labels are used anywhere, so the features cannot leak the target and need no per-fold refit.
"""
from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"]
PATH = Path("data/features/mask_recon.parquet")


def reconstruct(full: pd.DataFrame, log=print) -> pd.DataFrame:
    X = full[NUM + CAT + BOOL].copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    for c in BOOL:
        X[c] = X[c].astype(np.int8)
    half = np.random.RandomState(0).rand(len(X)) < 0.5
    res = {}
    for c in NUM:
        feats = [k for k in X.columns if k != c]
        t = X[c].to_numpy(dtype=np.float64)
        pred = np.zeros(len(X))
        for side in (True, False):
            fit, app = half == side, half != side
            m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.08, num_leaves=63, min_child_samples=100,
                                  subsample=0.7, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=12)
            m.fit(X.loc[fit, feats], t[fit])
            pred[app] = m.predict(X.loc[app, feats])
        r = (t - pred) / t.std()
        res[f"{c}__res"] = r.astype(np.float32)
        res[f"{c}__absres"] = np.abs(r).astype(np.float32)
        log(f"recon {c}: R2 {1 - np.mean((t - pred) ** 2) / t.var():.4f}")
    return pd.DataFrame(res)


def load_or_build(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The features for train rows and test rows (in the given row order: train.csv, then test.csv)."""
    if PATH.exists():
        F = pd.read_parquet(PATH)
    else:
        F = reconstruct(pd.concat([train, test], ignore_index=True))
        PATH.parent.mkdir(parents=True, exist_ok=True)
        F.to_parquet(PATH)
    assert len(F) == len(train) + len(test), (len(F), len(train), len(test))
    return F.iloc[:len(train)].reset_index(drop=True), F.iloc[len(train):].reset_index(drop=True)


if __name__ == "__main__":
    t0 = time.time()
    tr, te = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    if PATH.exists():
        PATH.unlink()
    a, b = load_or_build(tr.drop(columns="is_fraud"), te)
    print(f"wrote {PATH}: {a.shape[1]} columns, {len(a)} + {len(b)} rows, {time.time() - t0:.0f}s")
