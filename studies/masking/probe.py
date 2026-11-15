"""Does any form of 'masking' carry signal beyond what the best stack already has?

    python studies/masking/probe.py                 # everything (reconstruction step ~10-15 min on 12 cores)
    python studies/masking/probe.py --skip-recon    # descriptive tables + flag families only

Three readings of masking, each turned into a feature family:
  G1 sentinel / clipped cells: per numeric column, value == column min, == max, == mode, round value (no cents /
     no tenths), and a log value-count (how often the value repeats: a generator re-using a placeholder);
  G2 copied-value mask: the exact value also occurs in the original 20k-row dataset;
  G3 masked-feature reconstruction (label-free, MLM-style): hide one numeric column, predict it from all the
     others with LightGBM fitted on train+test rows (2-fold cross-fit over all rows, so no row predicts itself),
     features = residual and |residual| / column sd. No labels are used, so it cannot leak the target.

Incremental test against a strong reference: base = 0007_stack-pub-all's nested OOF (logit scale, CV 0.95233).
For each outer fold k of data/folds.csv: a logistic calibration of the base is fitted on the other folds, then a
small LightGBM (4 leaves, lr 0.02, 300 rounds, fixed: no early stopping on the scored fold) boosts from that
init_score on the family's columns, and predicts fold k. Control C0 = the same booster on the raw columns:
gains over C0 are what the masking features add beyond "re-boosting on what the stack already saw".
Everything is reported as per-fold AUC deltas vs the base (paired; same rows).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, "src")
from mask_recon import reconstruct as _reconstruct  # noqa: E402

NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"]
OUT = Path("work/masking")
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def load():
    tr = pd.read_csv("data/train.csv")
    te = pd.read_csv("data/test.csv")
    og = pd.read_csv("data/original/credit_card_fraud_2026.csv")
    return tr, te, og


def describe(tr, og):
    y = tr["is_fraud"].to_numpy()
    rows = []
    for c in NUM:
        x = tr[c].to_numpy()
        vc = tr[c].value_counts()
        mode = vc.index[0]
        dec = np.round((x * 100) % 100).astype(int)
        r = {"col": c, "nuniq": tr[c].nunique(), "top_share": vc.iloc[0] / len(x),
             "min_share": (x == x.min()).mean(), "max_share": (x == x.max()).mean(),
             "fr_min": y[x == x.min()].mean(), "fr_max": y[x == x.max()].mean(), "fr_mode": y[x == mode].mean(),
             "in_orig": np.isin(x, og[c].unique()).mean() if c in og else np.nan,
             "fr_in_orig": y[np.isin(x, og[c].unique())].mean() if c in og else np.nan,
             "fr_not_orig": y[~np.isin(x, og[c].unique())].mean() if c in og else np.nan,
             "round_share": (dec == 0).mean(), "fr_round": y[dec == 0].mean() if (dec == 0).any() else np.nan}
        rows.append(r)
    d = pd.DataFrame(rows).set_index("col")
    print(f"\nbase fraud rate {y.mean():.4f}")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(d)
    return d


def flags(full, og, n_train):
    """G1 (sentinel / clipped / repeated) and G2 (copied-from-original) columns, computed on train+test values."""
    g1, g2 = {}, {}
    for c in NUM:
        x = full[c].to_numpy()
        g1[f"{c}__ismin"] = (x == x.min()).astype(np.int8)
        g1[f"{c}__ismax"] = (x == x.max()).astype(np.int8)
        g1[f"{c}__ismode"] = (x == full[c].mode().iloc[0]).astype(np.int8)
        cents = np.round((x * 100) % 100).astype(int)
        if (cents != 0).mean() > 0.05:       # only for columns that normally carry decimals
            g1[f"{c}__round"] = (cents == 0).astype(np.int8)
        g1[f"{c}__logcnt"] = np.log1p(full[c].map(full[c].value_counts()).to_numpy()).astype(np.float32)
        if c in og:
            g2[f"{c}__inorig"] = np.isin(x, og[c].unique()).astype(np.int8)
    G1, G2 = pd.DataFrame(g1), pd.DataFrame(g2)
    G1 = G1.loc[:, G1.iloc[:n_train].std() > 0]
    G2 = G2.loc[:, G2.iloc[:n_train].std() > 0]
    return G1, G2


def reconstruct(full):
    """G3: label-free masked-feature reconstruction (src/mask_recon.py), cached in work/masking/."""
    cache = OUT / "recon.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    G3 = _reconstruct(full, log=say)
    G3.to_parquet(cache)
    return G3


def incremental(name, F, base, y, folds, raw=None):
    """Per-fold AUC of base calibrated, and of a small booster from that init on F (plus raw, if given)."""
    out = []
    for k in range(5):
        tr, va = folds != k, folds == k
        cal = LogisticRegression(C=1.0).fit(base[tr, None], y[tr])
        init = cal.decision_function(base[:, None])
        Z = F if raw is None else pd.concat([raw, F], axis=1)
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=4, min_child_samples=1000,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                               verbose=-1, n_jobs=12)
        m.fit(Z.iloc[np.flatnonzero(tr)], y[tr], init_score=init[tr])
        p = init[va] + m.predict(Z.iloc[np.flatnonzero(va)], raw_score=True)
        out.append((roc_auc_score(y[va], base[va]), roc_auc_score(y[va], p)))
    b = np.array([o[0] for o in out])
    a = np.array([o[1] for o in out])
    d = a - b
    say(f"{name:28s} AUC {a.mean():.5f}  delta vs base {d.mean():+.6f}  (folds {' '.join(f'{v:+.5f}' for v in d)}; "
        f"{(d > 0).sum()}/5 up, t={d.mean() / (d.std(ddof=1) / np.sqrt(5)):.1f})")
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-recon", action="store_true")
    ap.add_argument("--base", default="artifacts/0007_stack-pub-all/oof.npy")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tr, te, og = load()
    n = len(tr)
    y = tr["is_fraud"].to_numpy().astype(int)
    folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
    base = np.load(args.base).astype(np.float64)
    if base.min() >= 0 and base.max() <= 1:          # a probability OOF: boost from its logit, not from p itself
        base = np.log(np.clip(base, 1e-7, 1 - 1e-7) / (1 - np.clip(base, 1e-7, 1 - 1e-7)))
    say(f"base {args.base}: OOF AUC {roc_auc_score(y, base):.5f}")
    describe(tr, og)
    full = pd.concat([tr.drop(columns="is_fraud"), te], ignore_index=True)
    G1, G2 = flags(full, og, n)
    say(f"G1 {G1.shape[1]} cols, G2 {G2.shape[1]} cols")
    # univariate: AUC of each flag's in-fold residual signal is too noisy; report raw AUC of the strongest columns
    uni = {c: abs(roc_auc_score(y, G1[c].iloc[:n]) - 0.5) for c in G1.columns}
    print("strongest G1 columns (|AUC-0.5|):", ", ".join(f"{c}:{v:.4f}" for c, v in
                                                   sorted(uni.items(), key=lambda kv: -kv[1])[:10]))
    raw = full[NUM + CAT + BOOL].iloc[:n].copy()
    for c in CAT:
        raw[c] = raw[c].astype("category")
    for c in BOOL:
        raw[c] = raw[c].astype(np.int8)
    a0 = incremental("C0 control: raw columns", raw.reset_index(drop=True), base, y, folds)
    a1 = incremental("G1 sentinel/clip/repeat", G1.iloc[:n].reset_index(drop=True), base, y, folds)
    a2 = incremental("G2 copied-from-original", G2.iloc[:n].reset_index(drop=True), base, y, folds)
    a12 = incremental("raw + G1 + G2", pd.concat([G1, G2], axis=1).iloc[:n].reset_index(drop=True), base, y, folds,
                      raw=raw.reset_index(drop=True))
    if not args.skip_recon:
        G3 = reconstruct(full)
        a3 = incremental("G3 masked reconstruction", G3.iloc[:n].reset_index(drop=True), base, y, folds)
        a3r = incremental("raw + G3", G3.iloc[:n].reset_index(drop=True), base, y, folds,
                          raw=raw.reset_index(drop=True))
        d = a3r - a0
        say(f"raw+G3 vs C0 control: {d.mean():+.6f} (folds {' '.join(f'{v:+.5f}' for v in d)})")
    d = a12 - a0
    say(f"raw+G1+G2 vs C0 control: {d.mean():+.6f} (folds {' '.join(f'{v:+.5f}' for v in d)})")


if __name__ == "__main__":
    main()
