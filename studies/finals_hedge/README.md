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

## Fresh outer split recheck of the finals' additions (11-25, backlog #46)

**Question.** 156 keep/discard decisions were taken on the same five folds, so the stack-level gains behind the finals
could be fitted to that partition. Do they hold when the stack's own outer CV uses another split?

**Method.** `recheck_seed7.sh`: `member_probe.py --outer-seed7` refits the 0052 recipe with its outer CV on SKF(5,
shuffle, 7). Every member keeps its OOF, so this re-tests only the stack level, not the members' own fold choices.
DeLong paired SE per fold, no seed noise. Log `work/logs/recheck_seed7.log`.

| step | our folds | outer seed 7 |
|---|---|---|
| 0052 -> 0109 (+3 PyTabKit NN) | +7.2u, 5/5 | **+7.26 ± 2.52u**, 5/5 |
| 0109 -> 0135 (+2 Storytellers) | +4.77u, 4/5 | **+5.06 ± 3.87u**, 4/5 |
| 0135 -> 0152 (+5 LM-family members) | +6.0u, 4/5 | **+4.16 ± 2.59u**, 4/5 (per fold +10.7 +8.0 −13.6 +5.7 +10.0) |

- All three steps keep their sign and roughly their size. On seed 7, the five LM members alone give +0.94, +0.20,
  +0.75, +1.15 and −0.51u (sum +2.5u), against +4.2u together. As on our folds, the five add more together than
  apart.
- **Decision:** the finals 0152 + 0153 stand.
