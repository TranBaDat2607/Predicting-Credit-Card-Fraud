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