# Replica LLR: the generator's own likelihood ratio, from a replica trained only on the original rows (2026-11-24)

**Question.** The synthetic rows were sampled from a GReaT-style LM fine-tuned on the 20k original rows (339 frauds),
label first, at temperature ~0.7 (studies/deep_mining). Every member in the stack learns q(x | y) from the synthetic
samples (9.4k frauds per training fold). A replica of the generator itself (distilgpt2, GReaT's natural text, label
anywhere in a fresh field order, trained on the original rows only) gives an estimate of q(x | y) that never saw a
synthetic label. Its errors come from replica-vs-generator mismatch, not from the synthetic samples. Does its
likelihood ratio add to 0109? This was the one generator idea left untested (backlog #31: "Replica LLR not run").

**Replica.** The n42 replica of studies/lm_generator: distilgpt2, natural format (`col is value`, fields in a fresh
random order, the label as one more field), 60 epochs on the 20k original rows, batch 16, lr 5e-5, seed 42
(`work/lmstate/s6e11-lm-rep-m42-n42/lm/ckpt/n42/replica_b0_l0_n1_distilgpt2.pt`, trained 11-18 on GPU account B).

**Score.** For a row x and K random field orders: log q(fields | "is_fraud is <label>") under both labels, at sampling
temperature T (log-softmax of logits / T), log-sum-exp over orders, difference = the LLR. It uses no synthetic
label, so the OOF value of a train row is honest without folds (`src/score_replica.py`).

**Proof of concept (CPU, fold 0).** All 2,337 fold-0 positives + 10,000 random fold-0 negatives (AUC is unbiased under
negative subsampling), K = 2 orders, T in {1.0, 0.7, 0.55}, each with and without the column-name tokens. Screen = `studies/replica_llr/screen_subset.py`: 0109's pool
(0023's 108 + 0106-0108) with and without the column, 0052's C-bag cross-fitted over 10 random halves, paired DeLong.

**Gate (fixed before any result).** Primary variant: T = 0.7 (the measured generator temperature), log-sum-exp over orders.
Promote to the full GPU run (all train + test rows, K = 8, GPU account B 2x T4) if its fold-0 gain is > 0.
- First draft (same day, before any result): "> 0 with z >= 1". Loosened before any number came in, for two reasons:
  - the CPU screen (10k negatives, 2 orders) has little power;
  - the full run costs ~7 of the ~60 GPU-hours GPU account B has before the deadline (30 h now, 30 h after the 11-28 reset).
- The 5-fold run below is the real test.
- 11-24 20:10 (+07), before any screen number: the full GPU run was pushed without waiting for the CPU screen. The user
  asked that experiments run on GPU first. GPU account B runs two GPU sessions at once and its 25 h of quota expire on 11-28,
  so the gate no longer saves anything. The screen stays a diagnostic. The full-run rule below decides.
- 11-24 20:35: the CPU screen was stopped at the user's request, 0.8 of the way through its first order. It saved no
  result (it saves once per finished order), so no number was ever read. The GPU run covers fold 0 with every row and
  8 orders.
- The other temperatures and the values-only variant ("v": no column-name tokens, i.e. a uniform field-order prior) are
  diagnostics. If one of them is chosen for the full run, that choice was made on fold 0, so only folds 1-4 count as
  evidence for it.

**Full-run decision (fixed before any result).** Log the member and `stack_plus.py` it onto 0109 (and 0135). Keep if the mean
gain is > 0 with >= 4/5 folds up; inconclusive if it is positive but under 2 SE; discard otherwise.

## Results

**Full run** (`kernels/replica_llr/s6e11-replica-llr-n42`, GPU account B 2x T4, 4.38 GPU-h, 11-24): every train and
test row, K = 8 field orders, T in {1.0, 0.7, 0.55}, with and without the column-name tokens.

- Member 0136 (pre-registered T = 0.7, LSE over orders): single AUC 0.93690, folds 0.93529 / 0.93765 / 0.94234 /
  0.93677 / 0.93244. Test mean LLR -2.077 vs train -2.073: no train/test shift.
- On the stack (pre-registered rule: keep if mean gain > 0 with >= 4/5 folds up; inconclusive if positive but under 2 SE):

| stack | CV | gain vs parent | folds up | paired t | with seed noise | decision |
|---|---|---|---|---|---|---|
| 0137 = 0109 + 0136 | 0.95252 | +1.44u | 4/5 | 1.48 | z 0.35 | inconclusive |
| 0138 = 0135 + 0136 | 0.95257 | +1.35u | 4/5 | 1.25 | z 0.34 | inconclusive |

- The other variants (diagnostics, single AUC, all five folds): every one lands at 0.9362-0.9374. The highest is
  T = 1.0 without the name tokens (LSE 0.93739), +0.0005 over the primary, so the T = 0.7 choice was not unlucky.

| variant | LSE over 8 orders | mean over orders | 1 order |
|---|---|---|---|
| T 0.55 | 0.93624 | 0.93700 | 0.93391 |
| T 0.55, values only | 0.93684 | 0.93702 | 0.93407 |
| **T 0.7 (primary)** | **0.93690** | 0.93706 | 0.93400 |
| T 0.7, values only | 0.93718 | 0.93709 | 0.93416 |
| T 1.0 | 0.93728 | 0.93709 | 0.93398 |
| T 1.0, values only | 0.93739 | 0.93712 | 0.93415 |

**Conclusion.** The replica's likelihood ratio is a real signal on its own (0.937 with no synthetic label), but the
stack already holds almost all of it: +1.4u on either stack, under 2 SE. This matches the S6E10 lesson: a generator
replica is not enough, and the members learned from the synthetic rows already estimate q(x | y) better. Closed:
backlog #42, inconclusive.

**Top-50 fill (fixed 11-25, before any result).** GPU 1 of the GPU account D fold-4 session (`kernels/detective/s6e11-detany-f4`,
after Detective fold 4) scores every row again with 4 new orders (seed 1), T 1.0 / 0.7, adding top-50 truncation (HF's
`generate` default; tokens outside the replica's top 50 get log q = -30). The question is whether the generator's
truncation carries a signal the untruncated LLR lacks. It is tested like the primary: the T = 0.7 top-50 LLR (LSE over
4 orders) is stack_plus'd onto 0109. Keep if the mean gain > 0 with >= 4/5 folds up; inconclusive if positive but under
2 SE; discard otherwise.
- 11-25 12:00 (+07), before any result: the fill ran on the CPU. `src/score_replica.py` defaulted to `--dev cpu` and
  the Detective kernel's fill command did not pass `--dev`, so it scored 3.3 rows/s (~300 h for the pass). It saves
  after each finished order, so it saved nothing. It also holds the session open until its 10 h cap; Kaggle keeps the
  files already written, so Detective and anywhere fold 4 are not affected. Fixed: the scorer takes `$DEV`, and the
  fill passes `--dev` and stops at the session deadline. The same spec (every row, 4 orders, seed 1, T 1.0 / 0.7,
  top-50, bs 128) runs as its own kernel, `kernels/replica_llr/s6e11-replica-top50` (GPU account B 2x T4, one half of
  the rows per GPU). Test and decision rule unchanged.

**Top-50 result** (`kernels/replica_llr/s6e11-replica-top50`, GPU account B 2x T4, 2.38 GPU-h; `work/replica_top50/diag.py`,
`work/logs/replica_top50_diag.log`):

| variant (4 orders, seed 1) | LSE over orders | mean over orders | 1 order |
|---|---|---|---|
| T 0.7 | 0.93638 | 0.93676 | 0.93356 |
| **T 0.7, top-50 (pre-registered)** | **0.87345** | 0.81845 | 0.85405 |
| T 1.0, top-50 | 0.87360 | 0.80637 | 0.85418 |

- The replica's top 50 misses a token that the real row contains on 74-79% of orders: 1.2-1.4 tokens per row, under
  either label. The rows' tokens did come from the generator's top 50, so the replica's top-50 set does not match the
  generator's. The −30 floor turns those misses into noise.
- The miss counts differ by label in the right direction: frauds miss more tokens under "False", non-frauds under
  "True". The miss-count difference alone scores 0.683, but the stack gets nothing from it.
- **0145 = 0109 + 0144: −0.12u vs 0109** (2/5 folds, t −0.41) and −1.56u vs 0137, which adds the untruncated
  replica (1/5 folds, t −1.93). **Discard** under the pre-registered rule. Truncation adds no signal on top of the
  untruncated LLR.

## Replica bag (fixed 11-25 19:00 +07, before any result)

**Why.** Inside 0152 the replica is the largest single contributor (+2.47u, leave-one-out in studies/detective). A
replica is a distilgpt2 trained for 60 epochs on 20k rows, so its estimate depends on its training seed. Averaging
replicas trained with different seeds should shrink that noise.

**Run.** `kernels/replica_llr/s6e11-replica-bag` (GPU account B 2x T4): two more replicas, seeds 43 and 44, one per GPU.
Same n42 recipe (distilgpt2, natural format, 60 epochs on the 20k original rows, batch 16, lr 5e-5). Each then
scores every train + test row with 4 field orders (order seed 2) at T 0.7.

**Member.** The mean over replicas 42, 43 and 44 of each replica's T 0.7 LLR (LSE over its orders). Replica 42 has 12
orders: 8 from the full run and 4 from the top-50 run's untruncated T 0.7 variant.

**Test.** 0152 with the bag in place of 0136, against 0152. Keep, i.e. rebuild 0152 and its hedge, submit them, and
ask the user about the finals, if the mean gain > 0 with >= 4/5 folds up and fold-paired t >= 2. Inconclusive if it
is positive but under that; discard otherwise. Each replica's single AUC and the replicas' correlation are
diagnostics.

**Bag result** (`kernels/replica_llr/s6e11-replica-bag`, GPU account B 2x T4, 5.51 GPU-h: training 107-110 min per
replica, then 4 orders over all 999,944 rows at 304-318 rows/s per GPU; diagnostics `work/replica_bag/diag.py`,
`work/logs/replica_bag_diag.log`):

| replica | orders | single AUC (train rows) |
|---|---|---|
| r42 | 12 (8 + 4) | 0.93720 |
| r42, first 4 only | 4 | 0.93640 |
| r43 | 4 | 0.93314 |
| r44 | 4 | 0.93721 |
| **bag (mean of the three LLRs), 0159** | | **0.93801** (+11.1e-4 vs 0136's 0.93690) |

- **Seed matters.** At the same 4 orders, r43 is 33u below r42 and r44. Its run log shows nothing unusual (no loss is
  logged), so this reads as seed noise. Pairwise Pearson 0.945-0.965 (Spearman 0.934-0.956). The pair r42 + r44 alone
  scores 0.93874. Picking it after seeing the AUCs would be selection on the labels, so the bag stays as registered.
- **0160 = 0152 with 0159 in place of 0136: −0.31u vs 0152** (2/5 folds, fold-paired t −0.44, P(better) 0.47; per
  fold −2.2 +2.1 +0.1 −0.7 −1.0u). **Discard** under the rule above.
- The bag is a better replica alone, but the stack gains nothing from it. The stack takes from the replica only what
  the four LM members and the rest of the pool lack (studies/lm_coverage C). The 11e-4 the bag adds alone lies in the
  part those members already carry. **The replica family is saturated in 0152.** No more replica GPU runs.

## Per-field replica LLR (fixed 11-26 01:30 +07, before any result; backlog #47)

**Why.** The replica's LLR is a sum over the 24 fields (in a random order, each field conditioned on the ones before
it). Its error against the generator need not be the same in every field: numeric fields with many digit tokens may
diverge more between two fine-tuning runs than the low-cardinality ones. A logistic fit over the per-field
contributions can down-weight the noisy fields. That is a view of the generator the pool lacks; the bag (above) only
averaged the total. The prior is low, because the bag showed that a better replica total adds nothing to 0152.

**Run.** `kernels/replica_llr/s6e11-replica-field` (GPU account B 2x T4, cap 2.2 h, inside the 2.5 h left before the
11-28 reset): replica r42, every train + test row, 2 field orders (order seed 3), T 0.7, no truncation,
`src/score_replica.py --per-field` (each field's ", col is value" tokens. The 24 sums equal the row's total minus the
END token; the 48-row check printed 3 decimals, where END rounds to 0).

**Member (primary).** Per-field LLR = mean over the 2 orders of log q(field | ..., True) − log q(field | ..., False),
24 columns, standardized inside each training part. An L2 logistic regression (C = 1, fixed) is fitted on the 4
training folds and predicts the held-out fold. Test = mean of the 5 fold models' logits.

**Test.** 0152 + that member against 0152 (`stack_plus.py`). Keep, i.e. rebuild 0152 and its hedge, submit them and ask
the user about the finals, if the mean gain > 0 with >= 4/5 folds up and fold-paired t >= 2. Inconclusive if it is
positive but under that; discard otherwise. Diagnostics: the member's single AUC against the same 2 orders' total
LLR, the fitted per-field weights, and the 24 columns as a group on 0152 (`member_probe.py`).

**Per-field result** (`kernels/replica_llr/s6e11-replica-field`, GPU account B 2x T4, 1.11 GPU-h at 255-275 rows/s per
GPU; `studies/replica_llr/field_member.py`, logs `work/logs/replica_field_preview.log`, `work/logs/replica_field_probe.log`):

- The END token, left out of the fields, is ~0 on almost every row (|log q| median 2.4e-6, 99.9% 6.8e-4; on ~0.05% of
  rows the replica expected more tokens, up to 10 nats as a two-order mean). Its LLR alone scores 0.5011: no signal.
- Single fields: merchant_risk_score 0.734, cvv_retry_count 0.729, velocity_score 0.693, auth_method 0.687 alone.
- **Member 0161** (in-fold logistic over the 24 field LLRs): **0.94081**, against 0.93582 for the same 2 orders' total
  LLR (+499u, 5/5 folds) and 0.93690 for 0136 (12 orders). The fitted weights per unit of LLR follow the hypothesis.
  Categorical and low-cardinality fields get ~1 (merchant_category +1.85, customer_age +1.71, prior_disputes +1.19,
  auth_method +1.17). The numeric fields with many digit tokens are down-weighted: account_balance_usd 0.67,
  amount_usd 0.48, card_type 0.46, card_age_months 0.44, device_type 0.40, day_of_week 0.31.
- **0162 = 0152 + 0161: +0.27u vs 0152** (4/5 folds, fold-paired t 1.19, P(better) 0.53 with seed noise).
  **Inconclusive** under the rule; the finals stay. The 24 raw columns as a group cost −8.72 ± 2.53u (0/5).
- The member is +0.005 better alone and adds +0.3u to the stack, the same pattern as the bag. The field weights
  correct the replica toward what the raw-feature members of the pool already model. **Every form of the replica
  tried (total, bag, top-50, per-field) is saturated in 0152.**
