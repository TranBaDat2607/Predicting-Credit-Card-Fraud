# Finals hedge (backlog #19)

**Question.** Which second stack, averaged 50/50 with 0023, makes the best second final: close to 0023 in expected
score, but different where it can go wrong?

**Method.** `python studies/finals_hedge/hedge_eval.py <ids | ser:name>`. It takes the equal logit-rank average of
each candidate with 0023. No weights are fitted, so the averaged nested OOFs stay nested. It also reports the ratio
of (1 - Spearman with 0023) on test to the same quantity on train: a ratio above 1 means the candidate differs from
0023 more on unseen rows than its OOF shows.

| Candidate (50/50 with 0023) | CV of average | vs 0023 | Test/train disagreement | Public |
|---|---|---|---|---|
| goodpjw2008 wide_lm_stack -> **0038** | 0.95251 | +1.0e-04, 5/5 (optimistic) | 3.4 | **0.95309** |
| goodpjw2008 wide_stack | 0.95250 | +0.9e-04 (optimistic) | 2.4 | |
| 0035 level 3 | 0.95242 | +2e-06 | 0.6 | |
| 0007 old reference stack | 0.95238 | -1.9e-05 | 1.1 | |
| 0037 0023 at C=0.003 | 0.95238 | -1e-06 | 0.7 | |
| 0034 0023 without wide stacks | 0.95237 | -2.2e-05 | 3.7 | 0.95265 (alone) |
| 0036 independent, no goodpjw2008 inputs | 0.95228 | -1.05e-04 | 1.3 | |

The wide stacks' OOFs are optimistic, because their inputs include scored-fold early stopping, 10-fold members
and other stacks' OOFs. On the public board, though, the effect has the same sign as in CV and about half the size:
0034 is -3.8e-05 and 0038 is +6e-05, against a public paired SE of ~2.4e-05. A stack with no goodpjw2008
inputs is too weak to serve as a hedge.

**Decision.** Finals: 0023 (pick 1) and 0038 (pick 2). Ledger: 0034, 0036, 0037 and 0038 (`src/avg_blend.py`).

## Hedge on the new pick-1 candidate (fixed 11-25 18:20 +07, before the run)

0153 = 0110's recipe (equal logit-rank average with goodpjw2008 wide_lm, no fitted weights) with 0152 (0135 + the five
LM-family members, studies/detective) in place of 0109. Both sides share the wide_lm half, so the paired comparison
with 0110 measures only 0152 against 0109, at half weight; wide_lm's optimistic OOF cancels. 0153 replaces 0110 as the
hedge candidate if its gain vs 0110 is positive with >= 4/5 folds up. The finals go through `kgkit final pick` and
the user's choice.

**Result (11-25).** 0153: CV 0.95266, +8.51u vs 0110 (5/5 folds, fold t 3.15; seed-noise z 1.83). Public 0.95328 vs 0110's
0.95316 (+12u; public paired SE 7.8u). 0152: public 0.95323 vs 0135's 0.95331 (−8u against a CV gain of +6.0u; public
paired SE 8.7u). Weighting CV and public by precision: 0152 vs 0135 +2.9 ± 4.1u (P 0.75), 0153 vs 0110 +9.4 ± 3.9u
(P 0.99). The user chose 0152 + 0153 as finals; `kgkit final pick` ranks that pair first.
