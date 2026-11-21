# Endgame six: the six open backlog ideas, run against 0109 (2026-11-21)

**Question (user, 2026-11-21).** Run all six open backlog ideas (#34, #33, #35, #23, #36, #37). Any experiment that
takes more than 2 hours first gets a small proof of concept, and goes to the full run only if the proof of concept
shows a measurable improvement over the accepted baseline 0109. Report the improvement of each.

Units: 1u = 1e-5 AUC. Baseline: 0109_stack-0052-nn3 (CV 0.952510, public 0.95309).

## Rules fixed before any result

**Score of a candidate member** = what it adds to 0109: the 0052/0109 recipe (C-bag of exact-Newton L2 logistic fits
at C in {0.003, 0.01, 0.03, 0.1, 1} on z-scored logit-rank members; 0023's 108 members + 0106-0108) with and
without the candidate.
- All 5 folds available: outer 5-fold refit (`member_probe.py --base-add <3 NN> --ref 0109`), paired per-fold AUC
  differences, DeLong SE.
- Fold 0 only (a proof of concept): `fold0_screen.py`, the same recipe cross-fitted over 10 random halves of the
  fold-0 rows, with and without the candidate, paired DeLong on the scored half.

**Proof-of-concept gate** (an experiment over 2 hours): promote to the full run only if the fold-0 stack gain is
positive and at least 1 paired SE (z >= 1, P(gain > 0) >= 0.84). Otherwise the proof of concept is the result.
There is no minimum size (memory: no hard threshold). One gate per experiment, set here, not after.

**Decision on a full run** (logged with `stack_plus.py`, parent 0109): keep if the mean gain is positive with at
least 4/5 folds up and it survives the stack's outer CV on SKF seed 7; inconclusive if positive but under 2 SE;
discard otherwise. Only a kept or inconclusive-positive stack goes to the public LB, as a check (public paired SE
for close stacks is 3-16u).

**Honesty constraints** (the leakage mechanisms that faked gains before):
- No choice on the scored fold. GBDT: early stopping on a 10% inner slice of the training part, then a refit on
  the whole training part at that iteration count (`train_gbdt.py --es-inner 0.1`). RealMLP: fixed epochs
  (megayak's recipe, `stop_epoch=2`), and pytabkit's required validation set = rows of the training part.
- #33 pseudo-labels: the teacher of fold k is built only from models that never saw fold k (per-fold test
  predictions of own members). The student of fold k scores fold k and one fifth of the test rows, a fifth it did
  not train on.
- #36 distillation: 0109's OOF on fold k uses no label of fold k, but its OOF on the other folds does (their
  members trained on fold k). A student trained on train-row OOF of other folds therefore learns fold-k labels
  (the "diagnostic trap" of studies/public_members_scout: z up to +25). So the student never sees a label and is
  cross-fitted inside one fold: trained on half of fold k's rows with 0109's OOF as the target, it scores the other
  half. Test: the same inside test halves.
- #23 / #34 change only the training split of our own members; each row's prediction still comes from a model that
  did not train on it.

## The six experiments

| # | idea | design | > 2 h? |
|---|---|---|---|
| 34 | train on 90% (10-fold-within-5) | own GBDT (0026 recipe, honest stop) on 10 jobs: each frozen fold split in two halves; RealMLP the same | no: GBDT 11 min CPU; RealMLP 80 fits of 85 s on 2x T4, ~1 h (measured at 80 s/fit, so run in full) |
| 23 | multi-split bagging | own GBDT on fold seeds 7/11/13 + 42, mean logit per row; RealMLP the same | no: GBDT 3 x 8 min CPU; RealMLP 60 fits, ~40 min on 2x T4 |
| 33 | soft pseudo-label student | RealMLP trained on the training part + 240k test rows with labels drawn from a fold-safe teacher | yes: fold-0 PoC |
| 35 | TabICL | context = a subsample of folds 1-4, predict fold 0 | yes: fold-0 PoC |
| 36 | distil 0109 | RealMLP regressor on 0109's OOF margin, cross-fitted inside fold 0 | yes: fold-0 PoC |
| 37 | class-conditional flow | conditional neural spline flow on the numerics given the categoricals and y, log-likelihood ratio | yes: fold-0 PoC |

## Results

**None of the six improves on 0109 beyond noise.** Gains are what a candidate adds to 0109 (1u = 1e-5 AUC).

| # | idea | single-model effect | added to 0109 | gate / decision |
|---|---|---|---|---|
| 34 | train on 90% (10-in-5) | GBDT +40u (0118), RealMLP +30u (0127) | GBDT +1.48 +/- 1.71u (3/5, seed 7 +1.15u); RealMLP +0.87 +/- 1.03u (3/5, seed 7 +1.08u) | full run (no PoC needed for GBDT; RealMLP 2 GPU-h): inconclusive |
| 23 | multi-split bagging | GBDT +60u (0123), RealMLP +32u (0128) | GBDT +0.96 +/- 1.10u (4/5, seed 7 +0.34u); RealMLP +0.39 +/- 1.00u (2/5, seed 7 +0.37u) | full run: inconclusive |
| 33 | soft pseudo-label student | fold-0 AUC 0.95001 vs plain control 0.94997 | fold 0: +0.85 +/- 1.09u (z +0.77); vs the plain student -0.23u | PoC fail (0129) |
| 35 | TabICL | fold-0 AUC 0.94306 (60k context), 0.94294 (150k) | fold 0: -0.49 +/- 0.90u, -0.10 +/- 1.46u | PoC fail (0130, 0131) |
| 36 | distil 0109 into a student | honest student 47.5u below its teacher | fold 0: +0.03 +/- 0.39u | PoC fail (0124); the pre-registered design leaks (0125) |
| 37 | class-conditional flow | fold-0 AUC 0.875 | fold 0: -1.77 +/- 2.18u | PoC fail (0121) |
| 34+23 | the four members together (0132) | | +1.82u, 3/5, paired SE 1.6u (t 1.14); seed 7 +1.31 +/- 2.20u (4/5) | inconclusive; public check below |

The pattern of #34 and #23: variance reduction that is large for one model (+30 to +60u) and worth +0.4 to +1.5u to a
stack whose 111 members already average it out.

Public check (the pre-registered rule for an inconclusive-positive stack): 0132 scores 0.95301 public against
0109's 0.95309, -8u, with a paired public SE of ~7.5u for this pair (`ledger compare --public-n 60000`). Noise either
way, as expected for a +1.8u CV difference. Finals unchanged (0109 + 0110).

### Own GBDT members (0026 recipe, honest inner-slice stop; local CPU)

| record | member | CV (own) | stack gain on 0109 | folds up | per fold (u) | outer CV on SKF seed 7 |
|---|---|---|---|---|---|---|
| 0117 | 5-fold control (also the pseudo-label teacher's GBDT half) | 0.95053 | -0.03 +/- 0.59u | 2/5 | -0.6 +1.2 -1.9 +2.1 -0.9 | |
| 0118 | #34 10-in-5 (90% training rows) | 0.95093 | +1.48 +/- 1.71u | 3/5 | -3.0 +2.7 +0.7 +7.2 -0.3 | +1.15 +/- 1.72u (3/5) |
| 0123 | #23 multi-split: mean logit of 0117 + SKF seeds 7/11/13 (0119, 0120, 0122) | 0.95116 | +0.96 +/- 1.10u | 4/5 | +2.5 +1.5 -3.3 +2.1 +2.1 | +0.34 +/- 1.13u (3/5) |
| | 0118 + 0123 together | | +1.54 +/- 1.86u | 3/5 | -1.4 +2.9 -1.4 +7.1 +0.5 | +0.88 +/- 1.87u (2/5) |

- The scored-fold early stop of 0026 had inflated its CV by about 28u (0026 0.95081 vs 0117 0.95053, same recipe).
- 90% training rows: +40u as a single model, 5/5 folds (consistent with the learning curve of the error analysis).
  In the stack: the unique part's gradient z is +4.97 (control +1.63), but the refit gain is +1.5u, inside its SE.
- Four splits averaged: +60u as a single model over the one-split control (0.95116 vs 0.95056 mean fold AUC). In the
  stack it is +1.0u, under 1 SE, and +0.3u on the seed-7 outer split.
- Verdict (rule: inconclusive = positive but under 2 SE): 0118 and 0123 inconclusive. The single-model gains are real
  and large; the stack already gets the same variance reduction from its 111 members, so they do not carry over.

### Own RealMLP members (megayak's recipe, fixed 2 epochs; Kaggle 2x T4, `mlp_jobs.py --plan A`, 2.06 GPU-h)

| record | member | mean fold AUC | added to 0109 | folds up | per fold (u) | outer CV on SKF seed 7 |
|---|---|---|---|---|---|---|
| 0126 | 5-fold control, 8 seeds (= 0106's recipe with honest validation rows) | 0.95022 | +0.05 +/- 0.31u | 3/5 | +0.8 -0.8 +0.4 +0.4 -0.6 | |
| 0127 | #34 10-in-5, 8 seeds | 0.95052 | +0.87 +/- 1.03u | 3/5 | +4.5 -3.6 +3.9 +0.4 -0.9 | +1.08 +/- 1.02u (4/5) |
| 0128 | #23 4 splits x 4 seeds | 0.95054 | +0.39 +/- 1.00u | 2/5 | +4.8 -4.9 +2.2 -0.0 -0.2 | +0.37 +/- 1.04u (3/5) |
| 0132 | 0109 + 0118 + 0123 + 0127 + 0128 (stack record) | 0.95252 | +1.82u (paired SE 1.6u) | 3/5 | +4.0 -2.9 +2.2 +6.2 -0.4 | +1.31 +/- 2.20u (4/5) |

0126 reproduces megayak's 0106 (0.95022 vs 0.95023) without its scored-fold validation set.

### #33 soft pseudo-label student (proof of concept, fold 0; Kaggle, `--plan B --only pl`, 0.13 GPU-h)

Student = 0126's recipe trained on folds 1-4 plus the 239,987 test rows outside test part 0, their labels drawn per
seed from the fold-safe teacher (0117's and 0111's fold-0 models, which never saw fold 0). Paired control: the same
seeds 0-3 without pseudo-labels (plan A's f5 jobs, identical tags).

| record | candidate | fold-0 AUC | fold-0 stack gain on 0109 | gate |
|---|---|---|---|---|
| 0129 | pl student, 4 seeds | 0.95001 | +0.85 +/- 1.09u (z +0.77, 9/10 halves) | fail |
| | plain control, 4 seeds | 0.94997 | +1.07 +/- 1.01u (z +1.06) | (control) |
| | pl - control | | -0.23 +/- 1.03u (4/10 halves) | |

The control's fold-0 gain is the 5-fold +0.05u of 0126 seen on one fold. Pseudo-labels add nothing.

### #35 TabICL (proof of concept, fold 0; Kaggle T4, `poc_gpu.py`)

TabICL 2.2.0, context = all 9,352 positives of folds 1-4 + random negatives, raw 24 columns, 8 estimators, scores the
139,992 fold-0 rows (73 s per 10k rows at 60k, 520 s at 150k).

| record | context | fold-0 AUC | unique share vs 0109 pool | fold-0 stack gain | gate |
|---|---|---|---|---|---|
| 0130 | 60,000 | 0.94306 | 0.014 | -0.49 +/- 0.90u (z -0.55) | fail |
| 0131 | 150,000 | 0.94294 | 0.015 | -0.10 +/- 1.46u (z -0.07) | fail |

A larger context does not help. The full run (`poc_gpu.py --full`, ~1 h on 2x T4) was not pushed.

### #37 class-conditional flow (proof of concept, fold 0)

`kernels/six/poc_gpu.py --task flow`: zuko NSF, log p(13 numerics | one-hot categoricals, booleans, y), trained on
folds 1-4, fold-0 score = the log-likelihood ratio (8 dequantization draws).

| version | fold-0 AUC | unique share vs 0109 pool | fold-0 stack gain | gate |
|---|---|---|---|---|
| v1 (fraud x10, NSF 6 x 256, last of 30 epochs; Kaggle T4) | 0.70065 | 0.600 | -2.28 +/- 1.94u (z -1.18) | fail |
| v2 (fraud x1, NSF 4 x 128, wd 1e-4, epoch 8 of 20 chosen on a 5% training-part slice; local CPU), ledger 0121 | 0.87528 | 0.247 | -1.77 +/- 2.18u (z -0.81, 3/10 halves) | fail |

- v1's training curve showed the fraud conditional overfitting from epoch 4 (watch-slice fraud NLL 17.28 -> 20.72,
  legit flat at 17.4). v2 was specified from that curve alone, before any fold-0 result.
- The flow sees what no member sees in the same form (a quarter of its variance is outside the 111-member pool),
  yet that part carries no ranking signal the stack can use. #37 stops at the proof of concept.

### #36 distillation student (proof of concept, fold 0; local CPU)

`kernels/six/mlp_jobs.py --plan B --only reg`: pytabkit RealMLP regressor (megayak's net, 8 fixed epochs) on the
teacher's margin, trained on one half of fold 0 (StratifiedKFold(2, shuffle, 2026)) and scoring the other half; no
label anywhere. `distill_check.py` compares the student with its own teacher on the same rows.

**The student beat its teacher, which a label-free student should not do by much:** with 0109 as the teacher, seed 0
scores fold-0 AUC 0.95304 against 0109's 0.95168, +136.4 +/- 23.5u (z +5.8; +124u and +150u on the two halves),
correlation 0.997.

A leak path the pre-registered design missed: it assumed 0109's fold-0 values use no fold-0 label. That holds for a
member built on our split (its fold-0 values come from one model trained on folds 1-4) but not for a member built on
another split, whose model for a fold-0 row trained on other fold-0 rows. A student fitted on the teacher's values on
half A then carries half-B labels across. The fold signature shows 103 of 0023's 108 members on our split (F 6-975)
and 5 not: the two wide stacks (`ser_wide_lm_stack`, `ser_wide_stack`, F 0.0: the leaky wide_lm already on record),
sadam v6 xgb/lgb (F 1.1, 1.2) and slimypunk TabPFN (F 1.6). Even without a leak, per-row noise that only OOF values
have (one fold model per row instead of the test-time average) would let a student beat its teacher on fold 0
without any gain on test.

The check (decided before any stack screen of the student): the same student on a teacher without those 5 members
(`clean_teacher.py`: 0109's recipe on the 106 our-split members; CV 0.95231 vs 0109 0.95250, fold 0 0.95120 vs
0.95168).

| teacher (same net, seed 0, same half of fold 0) | student AUC | teacher AUC | student - teacher |
|---|---|---|---|
| 0109 (111 members) | 0.95361 | 0.95237 | +123.6 +/- 33.6u |
| clean 0109 (the 5 other-split members dropped) | 0.95126 | 0.95186 | -60.3 +/- 30.5u |

Dropping the 5 members costs the teacher 51u on these rows and turns the student from 124u above its teacher into
60u below it: a student that only imitates is worse than what it imitates, as it should be. The +124u came through
the 5 other-split members, a leak (or OOF-only noise) that the test rows cannot have. The design is corrected to the
clean teacher; the 0109-teacher student is not a candidate.

Over all of fold 0 (seed 0, each half scored by the student of the other half; `distill_check.py`, `fold0_screen.py`):

| record | student of | student fold-0 AUC | student - its teacher | fold-0 stack gain on 0109 | gate |
|---|---|---|---|---|---|
| 0124 | clean 0109 (honest) | 0.95073 | -47.5 +/- 20.9u (z -2.3) | +0.03 +/- 0.39u (z +0.08, 7/10 halves) | fail |
| 0125 | 0109 (leaky, for the record) | 0.95303 | +136.4 +/- 23.5u (z +5.8) | +83.4 +/- 9.0u (z +9.3, 10/10 halves) | (fake pass) |

#36 stops at the proof of concept. The leak would have passed every gate this study set: 10/10 halves, z +9.3.
The gain came only from the 5 other-split members, not from cross-fitting on random halves: the honest student uses
the same halves and gets +0.03u.
Only checking the student against its own teacher showed it. **Any model fitted on the stack's OOF values (a student,
a second-level model on OOF neighbours, pseudo-labels taken from train-row OOF) must use a teacher built only from
our-split members.**

## Files

- `kernels/six/mlp_jobs.py` (RealMLP plans A/B/C), `kernels/six/poc_gpu.py` (TabICL, flow; `--full` TabICL run),
  `kernels/six/make_kernel.py` (Kaggle wrapper); `src/train_gbdt.py --es-inner --scheme 10in5 --fold-seed`.
- `fold0_screen.py` (the PoC gate), `log_poc.py` (screen records), `build_members.py` (members from per-job
  predictions), `distill_check.py` (student vs its own teacher), `clean_teacher.py` (0109 without the 5 other-split
  members).
- Ledger: 0117-0132 (all decided). Logs in `work/logs/six_*.log` (not in git).
