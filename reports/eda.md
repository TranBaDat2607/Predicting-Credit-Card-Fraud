# Quick EDA

- train: 699,960 rows x 26 cols (143.3 MB)
- test: 299,984 rows x 25 cols (test/train ratio 0.43)

## Target

- classes: 0.0: 0.983, 1.0: 0.017

## Columns

| column | dtype | n_unique | missing% | top_share | test_missing% | drift_ks | unseen_in_test% | univariate |
|---|---|---|---|---|---|---|---|---|
| amount_usd | float64 | 13387 | 0.0 | 0.003 | 0.0 | 0.002 |  | 0.545 |
| hours_since_last_txn | float64 | 3633 | 0.0 | 0.005 | 0.0 | 0.001 |  | 0.568 |
| txn_count_last_24h | int64 | 12 | 0.0 | 0.255 | 0.0 | 0.001 |  | 0.62 |
| distance_from_home_km | float64 | 4365 | 0.0 | 0.002 | 0.0 | 0.002 |  | 0.504 |
| card_age_months | int64 | 49 | 0.0 | 0.072 | 0.0 | 0.003 |  | 0.502 |
| customer_age | int64 | 64 | 0.0 | 0.024 | 0.0 | 0.001 |  | 0.625 |
| account_balance_usd | float64 | 43317 | 0.0 | 0.001 | 0.0 | 0.002 |  | 0.506 |
| cvv_retry_count | int64 | 4 | 0.0 | 0.917 | 0.0 | 0.0 |  | 0.708 |
| velocity_score | float64 | 666 | 0.0 | 0.069 | 0.0 | 0.001 |  | 0.711 |
| time_of_day_hour | int64 | 24 | 0.0 | 0.049 | 0.0 | 0.002 |  | 0.5 |
| day_of_week | int64 | 7 | 0.0 | 0.146 | 0.0 | 0.004 |  | 0.508 |
| merchant_risk_score | float64 | 950 | 0.0 | 0.005 | 0.0 | 0.002 |  | 0.749 |
| prior_disputes | int64 | 5 | 0.0 | 0.855 | 0.0 | 0.001 |  | 0.532 |
| merchant_category | str | 12 | 0.0 | 0.222 | 0.0 |  | 0.0 |  |
| card_type | str | 5 | 0.0 | 0.493 | 0.0 |  | 0.0 |  |
| auth_method | str | 5 | 0.0 | 0.3 | 0.0 |  | 0.0 |  |
| channel | str | 5 | 0.0 | 0.391 | 0.0 |  | 0.0 |  |
| device_type | str | 8 | 0.0 | 0.339 | 0.0 |  | 0.0 |  |
| is_foreign_transaction | bool | 2 | 0.0 | 0.983 | 0.0 |  | 0.0 |  |
| is_new_merchant | bool | 2 | 0.0 | 0.848 | 0.0 |  | 0.0 |  |
| used_vpn | bool | 2 | 0.0 | 0.966 | 0.0 |  | 0.0 |  |
| ip_country_mismatch | bool | 2 | 0.0 | 0.984 | 0.0 |  | 0.0 |  |
| billing_shipping_mismatch | bool | 2 | 0.0 | 0.987 | 0.0 |  | 0.0 |  |
| is_ai_generated_scam_attempt | bool | 2 | 0.0 | 0.997 | 0.0 |  | 0.0 |  |

## Red flags

- class imbalance: rarest class share 0.0167 — stratify folds, check metric sensitivity, consider thresholds
---

# Deep EDA (2026-11-14) — what separates the top from a plain GBDT

Scripts: `studies/eda_deep/analyze.py`, `studies/eda_deep/screen_value_signal.py`; logs in `work/logs/eda_deep.log`,
`work/logs/screen_value_signal.log`. Screens use 2 folds of the frozen split; TE is nested (inner 5-fold) on the training part.

## Sanity: no leak, no shift
- Adversarial AUC 0.4985 (all folds 0.495–0.501). No feature drifts. CV = LB in expectation.
- AUC(id) 0.4985; fraud rate per 70k id block 0.0159–0.0173 (noise). No order or id leak.
- 0 train rows identical to an original-dataset row; no duplicates; test has no unseen categories, and unseen
  numeric values are rare (account_balance 2.2%, amount 0.5%, others ~0).

## 1. The signal is almost purely additive
- Depth-1 LightGBM (a GAM, no interactions) vs 4 leaves: gap only +0.00032 / +0.00062 (folds 0/1).
- Logistic regression 0.9419 vs GBDT 0.9477: the gap is per-feature *shape*, not interactions.
- Consequences: hand-crafted interactions and pairwise TE have little room (public repos measured −0.0024 for
  75 interactions). Gains come from finer per-feature shapes and from members that model the generator.

## 2. Value-level (synthetic-generator) signal is the biggest lever found
| feature | raw AUC | exact-value TE AUC | TE − raw |
|---|---|---|---|
| account_balance_usd | 0.506 | 0.536 | +0.030 |
| customer_age | 0.625 | 0.645 | +0.021 (non-monotone: very young low, 55+ high) |
| hours_since_last_txn | 0.568 | 0.585 | +0.017 |
| card_age_months | 0.502 | 0.510 | +0.009 |
| distance_from_home_km | 0.504 | 0.511 | +0.007 |
Screen on a 4-leaf LGBM (paired delta vs raw, mean of 2 folds):
| variant | delta | per fold |
|---|---|---|
| digit-prefix TE (integer / tenths / cents prefixes, α=100) | **+0.00126** | +0.00229, +0.00022 |
| exact-value TE (α=50) | +0.00111 | +0.00172, +0.00049 |
| exact-value counts (train+test) | +0.00024 | +0.00043, +0.00005 |
| original-data per-value lookups | −0.00004 | +0.00019, −0.00028 |
| **all value features together** | **+0.00205** | +0.00322, +0.00088 |
`dte0_merchant_risk_score` (TE of the integer part) ranks 3rd by gain, above raw merchant_risk_score: 4-leaf trees
under-fit the fine shape of the strongest feature, and the TE hands it to them directly.

## 3. Digit artifacts are weak on their own
- Last-digit / cents TE AUC ≤ 0.56. The share of values with 0/1/2 decimals barely moves the fraud rate (lift 0.99–1.3).
- velocity_score integer values: lift 0.66x overall, but conditional on magnitude it vanishes (integers sit at
  velocity ≤ 5.8, where fraud is rare anyway). Not an artifact.
- Exact-value counts for velocity/risk have univariate AUC 0.63, but that is mostly magnitude (rare values sit in
  the tails); in the model it adds only +0.0002.

## 4. The original dataset is a weak lever
- 20k rows, fraud 1.70%. Marginals differ a lot from the synthetic data (amount mean 132 vs 80, distance 22 vs 14,
  balance 3317 vs 2065): the generator did not copy the original distribution.
- A model trained on the original scores AUC 0.930 on synthetic train (vs 0.948 in-domain). A synthetic-trained model scores 0.941 on the original.
- Per-value lookups: ~0 gain. Low priority; at most a small diverse member trained with the original appended.

## 5. Where the baseline (0003) loses AUC
- 71.6% of frauds are already in the top 5% of OOF scores; only 40 frauds (0.3%) rank below the 30th percentile.
  Those look fully legitimate (no flags, low risk/velocity): label noise of the generator, irreducible.
- The loss is the ranking *inside* the high-risk crowd: within-segment AUC is lowest for Crypto Exchange (0.915),
  Gift Cards (0.928), Electronics (0.930), cvv_retry=1 (0.923), No Authentication (0.931).
- Lift table of the strongest signals: cvv_retry_count 2 → 25x, ip_country_mismatch 9.9x, is_ai_generated_scam 9.1x,
  billing_shipping_mismatch 7.8x, is_foreign 7.5x, Gift Cards 4.4x, Crypto 3.9x, No Authentication 3.9x, used_vpn 3.9x,
  Biometric 0.30x, merchant_risk top decile 3.3x / bottom 0.09x, velocity top decile 3.2x / bottom 0.07x.
- Noise features (TE AUC ≤ 0.51): time_of_day_hour, day_of_week, device_type, channel, card_type. Candidates for
  removal in an ablation (fewer spurious splits for the shallow trees).

## Actions (in backlog)
1. #1 nested digit-prefix + exact-value TE (screen +0.0013 / +0.0021 together): next experiment.
2. #5 GAM/spline member and #11 class-conditional density member: diverse, matched to the additive structure.
3. #7 target-first LM member on Kaggle GPU (246 h quota): the member the public blend crowd lacks.
4. #3 XGB/CatBoost on the same features, then a nested-CV blend. #6 original data and #4 pairwise TE deprioritised.
