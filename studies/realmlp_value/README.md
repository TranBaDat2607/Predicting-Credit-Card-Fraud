# Is there room for a new RealMLP member? (2026-11-16)

**Question.** Before spending GPU hours on our own RealMLP (backlog #18), is there evidence it can add to the
reference stack 0023 (nested CV 0.95240)? Checked with OOF predictions already on our folds; nothing new trained.

**Answer: no. Backlog #18 dropped.**

| Step | Test | Result |
|---|---|---|
| 1 | Leave-family-out: 0023 without yekenot's RealMLP (0024) | 0.95240, −2e-06 (2/5 folds, t=−0.10) |
| 1 | 0023 without all 11 RealMLP members (0025) | 0.95240, +1.2e-05 (2/5 folds, t=0.41): the family carries no unique weight |
| 2a | Residual booster: shallow LightGBM on all 24 raw features, `init_score` = stack logit, nested, inner early stop | −6e-06 pooled, 2/5 folds up, 1–6 trees per fold: no signal left in the raw features |
| 2b | Fold-0 screen, single features and pairs (top 8 by residual importance + the generative-EDA couplings) | every single within ±3e-06 (txn_count −3.3e-05); best pair velocity × hours +3e-06; amount × merchant_risk −1e-06 |
| 3 | Unique part of each member (regressed on the stack, label-free) added back in a nested 2-input stack | all 11 RealMLP members and our MLP 0012 −5.3e-05 to −8.1e-05, the same band as GBDT/GLM members (≈ the probe's own cost); NN mean corr with the residual 0.0095 vs 0.025 for others |

**Why.** The ~110 public members already hold every signal shape an MLP would pick up. That includes the smooth
class-specific couplings the generative EDA found. The RealMLP weight in 0023 is substitutable (removing the whole
family costs nothing), and nothing learnable is left in the raw features for a new member of any kind to point at.

**Caveat.** In steps 2–3 the stack's OOF on the training folds comes from stackers that saw the scored fold's labels (a
low-dof logistic model), so those gains are a slightly optimistic diagnostic. They came out ≤ 0 anyway.

**Ledger.** 0024, 0025 (ablations, discarded); reference stays 0023.

**Rerun.** `python studies/realmlp_value/residual_mining.py` (~8 min CPU; writes `results.json` here and the residual
increment to `work/`); step 1 is the two `src/stack.py ... --drop` commands recorded in the ledger `cmd` of 0024/0025.
