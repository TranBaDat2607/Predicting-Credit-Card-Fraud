# Experiment 1 — value-level nested target encoding (backlog #1)

## Why this one first
- It is the biggest measured lever, and it shows up in three independent places:
  - our 2-fold screen: +0.0021 with all value features;
  - the public ladder (discussion 755149): per-value TE +0.00113, then digit keys +0.00147;
  - evgendvorkin's XGB: 0.9503 with digit + exact TE.
- Every later step builds on it: seed-bagged TE, GLM-boost, and the stack with the public OOF banks.
- It is cheap: about 4–5 minutes on CPU.

## Hypothesis
The data is synthetic and rounded to the cent. Fraud rates differ by exact value and by digit prefix in ways a smooth
per-feature curve misses: `account_balance_usd` TE AUC 0.536 vs raw 0.506, `customer_age` 0.645 vs 0.625. With only 4
leaves, LightGBM cannot carve out these values itself. Handing them over as out-of-fold target encodings should lift
the CV by about +0.0015 to +0.0025, to roughly 0.9492–0.9500.

## Single change vs the accepted baseline
| | baseline 0003_lgbm-leaves4 | experiment |
|---|---|---|
| model, params, seed, folds, early stopping | 4 leaves, lr 0.08, seed 42, data/folds.csv | **identical** |
| features | 24 raw | 24 raw **+ 24 value-TE columns** |

The TE columns (`--te exact,digit` in `src/train_gbdt.py`):
- For each of the 6 continuous columns: the TE of its tens, integer part, tenths and exact cents value. A key
  identical to a finer one is skipped, so velocity_score gets 3.
- Plus the exact-value TE of `customer_age`.
- Smoothing α = 50 for exact values and α = 100 for prefixes, towards the training-part prior.

**Leak guard (nested):**
- Inside outer fold k, training rows get an *inner* 5-fold out-of-fold encoding.
- Validation rows of fold k and test rows get the encoding fitted on the whole training part of fold k.
- No label from fold k is ever used to encode fold k.
- Test predictions are the mean of the 5 fold models, each with its own encoding.
- A leaky TE "scores" 0.981 (public report). Any fold above ~0.955 means stop and audit.

## Command
```
python src/train_gbdt.py --model lgbm --name lgbm_leaves4_valuete \
  --params '{"num_leaves": 4, "learning_rate": 0.08}' --te exact,digit \
  --notes "backlog #1: + nested value TE (exact cents + tens/int/tenths prefixes, a=50/100) vs 0003" \
  > work/logs/exp_valuete.log 2>&1        # run_in_background
```

## Decision rule
`kgkit ledger compare <id> --truth data/train.csv:is_fraud --folds data/folds.csv:fold` against 0003.
- **KEEP** if the paired gain is ≥ 2 SE of the per-fold differences, at least 4 of 5 folds improve, and the gain is
  above the ROPE of 0.0002. It then becomes the new baseline.
- **INCONCLUSIVE** if it is positive but under 2 SE: run seed 43 for both arms.
- **DISCARD** if it is ≤ 0.
- **Leak audit** (`validation-auditor`) if the gain is above +0.005 or any fold is above 0.955.

Then submit it once: there is still no submission, and we need the CV→LB calibration point. The expected public
score is about 0.950, around rank 800 today.

## Road to a solid placement (each step = one experiment, same protocol)
| # | experiment | expected CV | evidence |
|---|---|---|---|
| 1 | value TE (this) | ~0.9495 | screen +0.0021; ladder steps 3–4 |
| 2 | early stopping on an inner slice, not the scored fold (#14); then seed-bag the TE (#13) | +0.0002 | 755149, asteriospanoras s5 |
| 3 | GLM-boost: newton-cholesky logistic regression on TE logits → 4-leaf LGBM with init_score (#12) | ~0.9510 | 755149: +0.00056 |
| 4 | members on the same features: CatBoost / RealMLP / GAM (#3, #5), plain logistic stack | ~0.9513 | XGB adds nothing (ρ 0.997), so pick different families |
| 5 | pool the public OOF banks after checking their fold column equals ours (#8); nested logistic stack on logit-ranks | ~0.9526 nested, ~0.953 public (rank ~250) | 757897: 0.95261 nested |
| 6 | our own target-first LM, 2+ seeds, on Kaggle GPU (#7); class-conditional density member (#11) | +? (what the crowd lacks) | the only kind of step that held up on nested CV |

Finals: one nested-CV-best file, plus one genuinely different hedge. Never tune on the public LB: a kept public probe has a
measured expected private value below zero.
