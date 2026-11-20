# Deep mining: searching for a new signal beyond stack 0023 (2026-11-18)

**Goal.** Find an information source that improves the reference stack 0023 (nested CV 0.95240, public 0.95303)
by at least +2e-4 nested CV with 4/5 folds up, validated by the validation-auditor. A well-supported negative
conclusion was also acceptable.

**Answer: negative.** None of the 8 directions produced a signal. Every candidate lands within ±5u of 0023
(1u = 1e-5), far inside the 20u ROPE and at or below the paired SE of 1.7–2.7e-5. The generator is now
identified as target-first, tempered (T = 0.7) LM sampling, and the public target-first LMs in 0023 already
model that. The public top (+657u over us) is consistent with public-LB probing, and nothing honest in public
comes close to it.

Scripts are in `studies/deep_mining/` (README there), logs in `work/dm/logs/`, ledger records 0039–0044
(phase "Deep mining: new-signal probes vs 0023").

## 1. Method

- **Fast exact harness.** The 0023 member matrix is cached (108 standardized logit-rank columns). The 0023 recipe
  is refit per outer fold with candidate columns appended. Without candidates it reproduces 0023's OOF
  bit-for-bit, at 16 s per refit (`dmlib.nested_stack`, `check_repro.py`). The C is fixed at 0.03, which 0023's
  inner CV chose in every outer fold.
- **Strictly OOF target-derived features.** Fold-k rows only use labels from folds ≠ k: the kNN labels, the per-fold
  Chow-Liu fits and the in-segment booster, which early-stops on an inner slice of the training part. Label-free
  features may use train + test. Models trained on the original data never see a synthetic label.
- **Verdicts.** Paired per-fold deltas vs 0023, plus `kgkit ledger compare` (influence-function paired SE).

## 2. Ranked leads and results

Leads are ranked by prior plausibility of a large (≥ 20u) gain, judged before the probes ran.

| # | Lead | Probe | Result vs 0023 | Verdict |
|---|---|---|---|---|
| 1 | **Row-order leakage** (an untapped source would not be in any public member) | label and residual autocorrelation at lags 1–1000; neighbour-window residual means (±1…±1000); lag-1 dependence of every feature in train and in test; fraud rate and residual by id mod m (m = 2…1024) | no lag above \|z\| = 1.7; the ±1 window z = −2.5 is one of 20+ tests and has the wrong sign; feature lag-1 \|z\| ≤ 2.1; id-mod χ² p = 0.10–0.99. Train ids 0–699,959 and test 699,960+ are contiguous, so neighbour labels could not reach test anyway | **negative**: rows were shuffled before ids were assigned |
| 2 | **Near-duplicates / label propagation via copies** | rows equal on 23 of 24 columns; exact multi-value co-occurrence vs a column-shuffled null (train + test, 1M rows) | 0 rows; pair ratios 1.01–1.10 (amount × balance, amount × risk: ordinary correlation); triples tiny | **negative** |
| 3 | **Class-specific memorization of original rows** (only ~340 original frauds, so a fine-tuned LM should memorise them hardest) | max number of exactly matching columns with any original fraud row vs equal-size random original legit subsets (6 high-card columns, and all 24) | stack +1.1u, 2/5 folds; the 24-column difference has AUC 0.77 alone, but that is class-conditional marginals, not copying | **negative** (0039) |
| 4 | **Transductive kNN / label propagation** | strictly OOF kNN label means, k = 10/50/200, rank-gauss numerics + one-hot (brute-force torch) | alone 0.716 / 0.827 / 0.882; stack −1.9u, 1/5 | **negative** (0041). Adversarial AUC 0.4985 (no density-ratio signal) and label-free train+test pretraining (AO-ARM, RTD) gave nothing earlier |
| 5 | **Hard segment No Auth × CVV 0/1** (9.5% of rows, 34.5% of frauds, within-segment AUC 0.934) | (a) gated stack: 108 members × segment; (b) LM/GLM/NN/wide family means × segment; (c) 15 auth × cvv cell intercepts; (d) LightGBM residual booster inside the segment from the 0023 logit | (a) −1.5u at C = 0.01 and −3.6u at C = 0.03; (b) −2.4u; (c) −4.0u; (d) stops at 1–13 trees, within-segment AUC 0.93440 vs 0.93441 | **negative** (0044). Within-cell AUCs are 0.91–0.93 in every auth × cvv cell, so No Auth is not uniquely hard: the loss is spread evenly |
| 6 | **Generator forensics: formatting, ranges, row aggregates** | decimal-length mix by class; values outside the original ranges; 8 row aggregates (#short decimals, #integer floats, #round values, mean/min log value-frequency, #rare values, #mode values, last-digit sum) | decimal mix as in the original (8–11% one-decimal values, from dropped trailing zeros; fraud rate 1.79% vs 1.66%, already in digit TE); **0** values outside the original ranges; aggregates −4.2u, 1/5 (typicality alone AUC 0.83) | **negative** (0040) |
| 7 | **Original data as conditional information** | LightGBM (4 / 16 leaves) and LR trained only on the 20k original rows, applied to synthetic | alone 0.932 / 0.927 / 0.934; stack −1.0u / −1.5u / +0.1u, all three together +0.1u | **negative** (0042) |
| 8 | **Alternative generator family** (materially different from autoregressive LMs) | class-conditional Chow-Liu tree Bayesian networks (32-bin numerics), fitted per fold, LLR | alone 0.930; stack +0.0u, 3/5 | **negative** (0043). The cheap probe fails, so no GPU was requested |

### Generator fingerprint (forensic finding, no signal)

Each synthetic marginal was compared with the original marginal sharpened by 1/T (`probe_temperature.py`). Every
categorical, boolean and low-cardinality column fits **T = 0.68–0.73**, and KL drops to ~0 (prior_disputes 0.036 →
0.0000, cvv_retry 0.032 → 0.0001, the bools → 0). Median T over the drifting columns is **0.70**, which is GReaT's
default. The label marginal is **not** tempered: 1.67% synthetic vs 1.70% original, where T = 0.7 would shrink it
several-fold. So the label was drawn from its marginal as the start column, and the row was generated given the
label. The Bayes-optimal scorer for these data is therefore the tempered class-conditional likelihood ratio, which
is exactly what the five target-first GPT-2 LMs in 0023 estimate. This explains why every other family has
saturated: AO-ARM, RTD, TabPFN, kNN, Chow-Liu and the masked MLP.
c
What remains untested is a GReaT replica: distilgpt2 fine-tuned on the original data, used as an LLR column or as
the initialization of a target-first LM. It needs GPU (5 folds × ~7 GPU-h for an LM), and `transformers` is not
installed locally, so no cheap CPU probe exists. The prior is weak: S6E9 2nd measured +2.8u for replica LLR
columns, a seventh of the ROPE, and our own target-first LM (0016/0017) added −2.2u. The GPU gate was not met, so
no extra GPU was requested.

## 3. Leaderboard-gap analysis

Public leaderboard on 2026-11-17 18:20 UTC: 2,113 teams. We are rank 345 at 0.95309 (0038).

| rank | 1 | 2 | 3 | 4 | 5 | 10 | 20 | 50 | 100 | 200 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| public | 0.95960 | 0.95837 | 0.95648 | 0.95539 | 0.95504 | 0.95449 | 0.95447 | 0.95432 | 0.95423 | 0.95379 | 0.95331 |
| submissions | 161 | 64 | 152 | 21 | 88 | 55 | 58 | 16 | | | |

**Honest ceiling.** The best published honest nested OOF is ~0.9526 (davutkursun V14 0.95259, sameershaikh27
0.95255–0.95260 as an upper bound, goodpjw2008 wide_lm 0.95257 with leaky inputs). Our nested 0.95240 sits there
too. Honest files score about public = CV + 6e-4 (0023: 0.95240 → 0.95303), so the honest public ceiling is about
**0.9532**. Ranks 11–40 sit at 0.95440–0.95448. These are public "ladder" files whose authors say they fit a
regression model of the public board: one step is −12.4u on replayed OOF with 0/5 folds up.

**How large is +657u in labels?** `lb_oracle.py` uses 0023's honest OOF as a fake test of 300k rows, with 60k public
rows and ~1,000 public positives. Moving only the k lowest-ranked public positives to the top gives:

| k fixed (of ~1,000) | 1 | 3 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| public gain | +84u | +237u | +371u | **+655u** | +1,107u | +2,077u |

The #1 team's margin over us (+657u) is worth **about 10 public labels**: the lowest-ranked public positives, which
sit above only 25–42% of public negatives. #2 (+534u) is worth about 8, and #3 (+345u) about 5.

**Can about 160 submissions find them?** `lb_probe_sim*.py` simulates a naive group-testing prober. It moves blocks
of low-scored rows to the top, reads the public AUC change (rounded to 5 decimals), keeps blocks whose gain beats the
expected cost of their public negatives, bisects them, and finally lifts the isolated rows. It uses no labels except
through the public score. Mean over 8 fake tests:

| probes | public gain | private gain |
|---|---|---|
| 64 | +63u | 0u (isolating single rows) / −4u (isolating 24-row blocks) |
| 161 | +170–230u | **0u** (single rows) / −25u (24-row blocks) |

Even this crude prober recovers a third of #1's margin with #1's submission count, with **no** private gain. It is a
floor on what probing can do, not a ceiling.

**Where the band above us comes from** (checked after the auditor's review):
- **0.9543–0.9545 (ranks ~11–60, many teams with 3–20 submissions).** These are copies of the two top public notebooks,
  which score exactly 0.95447 (asteriospanoras) and 0.95446 (goodpjw2008). By their own text they are board-fitted.
  asteriospanoras: "We built it by steering on a model of the public board … a pure public-board file with no OOF
  reading". goodpjw2008 fits "a model of the public board" on 111 scored files, adds one step worth +1.5u nested on
  top of base files "built by steps chosen on the public board", and points readers to its CV-backed file (OOF 0.95266)
  for private. A low submission count does not mean an honest file: the copier inherits the author's public fitting.
- **#4 0.95539 (21 subs) and #5 0.95504 (88).** These are +60 to +95u above that copyable 0.9544 base, i.e. 1–2 labels'
  worth (§ oracle table). A handful of probes from a board-fitted base can do that.
- **#1 0.95960 (161 subs), #2 0.95837 (64), #3 0.95648 (152).** These are +520u, +390u and +200u above the 0.9544 base.
  For #1 and #3 that is consistent with probing at their submission counts. #2 (about 6 labels from 64 submissions)
  needs a much better prober than ours, or something we cannot see. We cannot prove probing for #2. Paired public-split
  noise (auditor bootstrap: SD 17–62u between 0023 and a member) does not explain it either.

**Verdict.** The band directly above us (0.9533–0.9545) is board-fitted public files; their authors say so. The top 5
sit 60–520u above that band, which is consistent with additional public probing. That is proven feasible for the
size of #1's and #3's margins, but not for #2's. **No honest evidence of a +200u signal exists anywhere public**: it
would need an OOF above ~0.957, against an honest frontier of ~0.9526. Even if #2 holds something real, it is
unpublished and unreproducible from our position. Expect the board-fitted band to fall back on private (the user's own
S6E10 lesson: public 1st 0.96473 → private 0.96027).

## 4. Recommended final two (nested-CV evidence; public LB not used for choosing)

| pick | file | nested CV | per-fold vs 0023 | public | role |
|---|---|---|---|---|---|
| 1 | **0023** stack-pub-all-q17-nosameer | 0.95240 | — | 0.95303 | honest reference; every member has verified folds and no scored-fold early stopping |
| 2 | **0038** = 50/50 logit-rank average of 0023 and goodpjw2008 wide_lm_stack | 0.95251 | +1.2 / +0.6 / +0.8 / +0.4 / +2.0u (5/5) | 0.95309 | hedge: an independently built 201-member stack. Its OOF gain is optimistic (leaky inputs), but it carries real signal on test (0034 ablation −3.8e-05 public) |

Nothing from this study changes the picks. No candidate beat 0023, so no new submission was made (0 of the 2 daily
allowed). Picks 1 and 2 are those of studies/finals_hedge, chosen by nested CV.

## 5. Validation-auditor review of the screening harness

Verdict: **CLEAN.** The harness is unbiased and adequately powered; the negative conclusion stands for every source
screened.
- **No false negatives from the fixed C = 0.03.** With the new column scaled ×10 (penalty cut 100×), the Chow-Liu
  coefficients are unchanged (0.061–0.098) and the deltas stay null: +3.6e-6, t = 0.22, 3/5. kNN stays at −1.9e-5, 1/5.
- **No missed nonlinear gain.** A quadratic level 3 ([s, f, s·f, f², s²] vs [s, s²]) gives Chow-Liu −3.3e-6 (3/5)
  and kNN200 −1.5e-5 (2/5).
- **Power.** The paired fold-delta SE is ~1–2e-5, so +5e-5 would show at t ≈ 3. A +2e-4 effect could not hide.
  The only "significant" result is negative (forensic −4.2e-5, t = −2.4).
- **Leakage.** No self-neighbours in kNN; Chow-Liu, kNN and the segment booster are fitted per fold. The usual
  second-order optimism of stacked OOF members can only inflate results, not hide signal. Forensic, memo and
  original-data features use no synthetic labels.
- **Correction adopted.** The probing simulation alone does not explain #2/#4 or the 0.9545 cluster. §3 now
  attributes the cluster to board-fitted public notebooks (their own statements) and limits the probing claim to
  #1/#3.
- **Minor.** The kNN probe uses an unweighted metric, and the misleading comment is fixed. The segment booster is a
  weak test, and the gated stack (0044) is the stronger one, also null.

## 6. Follow-up: stacking every "partly informative" part together (2026-11-18)

**Question (user).** Several parts carry predictive information on their own (kNN 0.88, Chow-Liu 0.93, original-only
models 0.93, typicality 0.83, our own LMs/AO-ARM/RTD/BPE GBDT). Each fails the +2e-4 bar alone, but stacked together
could they still lift the private score, since Kaggle ranks on the full-precision score?

**Test** (`studies/deep_mining/joint_parts.py`). The three combinations were fixed before seeing any result: (A) all 18
screen columns, (B) all 7 own near-miss members (0008, 0012, 0016, 0018, 0026, 0030, 0032), (C) all 25. Each was added to
the 0023 recipe as a nested refit, at C = 0.03 and with inner-CV C. "Fake private" = the paired AUC gain on 400 random
240k-row subsets of the nested OOF, the size of the private split.

| Combination | Nested fold-mean vs 0023 | Folds up | Fake private: mean (SD) | P(private gain > 0) | Ledger |
|---|---|---|---|---|---|
| A: 18 screen columns | −4.9u (inner C: same) | 2/5 | −4.0u (5.6u) | 0.24 | 0045 discard |
| B: 7 own near-miss members | −0.2u (inner C −1.4u) | 4/5 (fold 2 −9.7u) | +0.5u (5.4u) | 0.55 | 0046 discard |
| C: all 25 | −5.4u (inner C −5.4u) | 2/5 | −5.2u (7.8u) | 0.27 | 0047 discard |

**Answer: no.** Adding all the parts together scores worse than adding any single one. Each extra column with
~0 incremental signal adds weight-estimation noise to the 108-member logistic fit. The better combination (B) is a
coin flip on private, and the others lose in three draws out of four. Full precision does not change this. The nested
CV measures the same quantity as the private board on 700k rows instead of 240k. When CV cannot tell a change from
zero, its private effect is decided by which rows are private (SD ~5–8u), not by the change.

*Correction (later on 2026-11-18): the fake-private draws above take 240k of the 700k OOF rows without replacement, which understates the SD of a fresh 240k-row sample by ~19% (finite-population factor sqrt(1 - 240/700) = 0.81). With the corrected spread the probabilities move toward 0.5 by a few points (e.g. 0.24 -> ~0.28); no conclusion changes. studies/stack_strategies uses a paired DeLong SE instead.*

**What top 3 would take.** Private standings of the previous episode (S6E10, same generator family; from the
S6E10 workspace's post-mortem): 315 teams scored 0.96237–0.96238 (ranks 75–389). The winner scored 0.96318, +81u
above that crowd, about 17 paired SEs. The top places got there from a class-conditional generative member that the
public pools lacked (+3.7e-4 to +6e-4 private). Here the paired SE is ~4× larger (1.8e-5 vs 4.6e-6, since fraud is
rare), so the same standing means roughly +2e-4 to +4e-4 above the crowd. The parts above are worth −5u to +0.5u:
40–100× too small, with the wrong expected sign.

**The S6E10 lever is already in the crowd.** megayak's `lm_member.py`, which the public S6E11 LMs and our 0016 run, first
trains a replica on the 20k original rows (60 epochs, label written first) and then fine-tunes it target-first on the
synthetic folds: the S6E10 1st-place recipe. So everyone pooling the public banks already holds it. A path out of the
crowd would need a generative member clearly better than those LMs, e.g. a larger or longer-trained LM, or a seed bag.
That is the only direction left with a nonzero prior: +0–10u expected, with a small chance of more. It needs a fold-0
GPU screen before any 5-fold run.
