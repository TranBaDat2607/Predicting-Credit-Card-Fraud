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
| 34 | train on 90% (10-fold-within-5) | own GBDT (0026 recipe, honest stop) on 10 jobs: each frozen fold split in two halves; RealMLP the same | GBDT no; RealMLP PoC first |
| 23 | multi-split bagging | own GBDT on fold seeds 7/11/13 + 42, mean logit per row; RealMLP the same | GBDT no; RealMLP PoC first |
| 33 | soft pseudo-label student | RealMLP trained on the training part + 240k test rows with labels drawn from a fold-safe teacher | yes: fold-0 PoC |
| 35 | TabICL | context = a subsample of folds 1-4, predict fold 0 | yes: fold-0 PoC |
| 36 | distil 0109 | RealMLP regressor on 0109's OOF margin, cross-fitted inside fold 0 | yes: fold-0 PoC |
| 37 | class-conditional flow | conditional neural spline flow on the numerics given the categoricals and y, log-likelihood ratio | yes: fold-0 PoC |

## Results

(filled in as they come)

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

### #37 class-conditional flow (proof of concept, fold 0)

`kernels/six/poc_gpu.py --task flow`: zuko NSF, log p(13 numerics | one-hot categoricals, booleans, y), trained on
folds 1-4, fold-0 score = the log-likelihood ratio (8 dequantization draws).

| version | fold-0 AUC | unique share vs 0109 pool | fold-0 stack gain | gate |
|---|---|---|---|---|
| v1 (fraud x10, NSF 6 x 256, last of 30 epochs; Kaggle T4) | 0.70065 | (screened with the TabICL output) | | |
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
Only checking the student against its own teacher showed it. **Any model fitted on the stack's OOF values (a student,
a second-level model on OOF neighbours, pseudo-labels taken from train-row OOF) must use a teacher built only from
our-split members.**
