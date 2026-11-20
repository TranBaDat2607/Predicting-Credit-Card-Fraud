# A stronger generator LM: GPT-2 medium vs GPT-2 small vs the generator's own format (2026-11-18)

**Question.** The target-first LM is the family the stack leans on most. Its four public GPT-2 small members
average to 0.95106 (+63u over the best of them). Does a bigger model of the generator's family (GPT-2 medium,
355M) add more to the 0052 stack than another GPT-2 small seed? Does the format the generator most likely used
(distilgpt2, natural text) add a view the compact-format members lack?

**Arms** (megayak's recipe, `third_party/megayak_lm/lm_member.py`, patched for resumable multi-session runs).
All three use seed 42, megayak's own seed; fp16 + GradScaler on T4. Replica: 60 epochs on the 20k original rows.
Fine-tuning: 8 epochs, batch 32, lr 5e-5. OOF: K=10 random column orders.

| tag | model | format | role |
|---|---|---|---|
| s42 | GPT-2 small (124M) | compact (one token per column) | control: same seed and recipe as megayak's public run |
| m42 | GPT-2 medium (355M) | compact | candidate |
| n42 | distilgpt2 (82M) | natural text ("col is value, ...") | GReaT's default model and format |

**Decision rule** (fixed before any result; no minimum gain, every number with its SE):

- **Promote m42** to folds 2-4 plus test if it beats s42 on both fold 0 and fold 1 in single-model AUC (paired
  DeLong on the same rows), **and** the 0052-recipe stack with m42 beats the stack without it on both folds.
- **Promote n42** as a diversity member if its stack gain is positive on both folds.
- **s42**: its fold 0 against megayak's fold 0 (0.94851) says whether a T4 fp16 run with megayak's seed lands
  where his did. Its stack gain decides whether more GPT-2 small seeds are worth a 5-fold run.
- GPT-2 large only if m42 is promoted.
- The eval curves (all positives + 20k negatives of the held-out fold, 2 orders, every 2 epochs) describe the
  recipe. They are not used to pick an epoch for the fold they were measured on.

**Tool.** `probe_member.py` reports, for each fold a run has:

- AUC, and the AUC of the mean of per-order log-odds;
- paired differences with DeLong SEs, vs the reference run and vs megayak;
- the stack gain under the 0052 recipe: C-bag of exact-Newton L2 logistic fits on 0023's 108 members. It is
  cross-fitted across the folds the runs share; with a single shared fold, over random halves of that fold.

The DeLong SE ignores the stack-fit noise.

**Context, before the screen** (our own T4 runs of the same recipe, 2026-11-14; `probe_member.py` test):

| run | fold 0 AUC | fold 1 AUC | vs megayak (fold 0 / 1) | stack gain (fold 0 / 1) |
|---|---|---|---|---|
| megayak (public, seed 42, laptop GPU, bf16) | 0.94851 | 0.95068 | | (in the pool) |
| goodpjw2008 rerun, seed 7 (public) | 0.94754 | 0.94977 | −97u / −91u | (in the pool) |
| own s11 (T4, fp16) | 0.94622 | 0.94907 | −228 ± 53u / −161 ± 50u | +2.1 ± 0.9u / +2.1 ± 1.4u (cross-fold) |
| own s12 (T4, fp16) | 0.94697 | | −153 ± 51u | −0.8 ± 0.6u (4 halves of fold 0) |

Two own seeds differ by 75 ± 47u on fold 0, but all three reruns sit 90-230u below megayak on both folds. The only
code differences from megayak's script are fp16 + GradScaler (T4 has no bf16) instead of bf16, and the data paths.
A weaker seed still adds to the stack (s11 +2.1u on both folds), so LM seeds carry value beyond their own AUC.

Seed noise: the compact reruns spread 60-70u per fold (s7, s11, s12, megayak). The two natural-format public runs
(masaya, s2026: same code, different seeds) agree within 31u on fold 0 and 5u on fold 1. A one-seed m42 vs s42
difference therefore carries seed noise on top of its DeLong SE.

**Measured costs on Kaggle T4** (one GPU, 2026-11-18 session logs):

| | GPT-2 small, compact | GPT-2 medium, compact | distilgpt2, natural |
|---|---|---|---|
| replica epoch (20k rows, batch 16) | 1.36 min (245 rows/s) | 4.38 min (76 rows/s) | 2.12 min (157 rows/s) |
| replica, 60 epochs | 82 min | 4.4 h | 2.1 h |
| scoring, rows/s (both labels, one order) | | 186 | |
| one fold: 8 epochs on 560k rows + OOF (K=10), projected | ~5.7 h | ~16 h (two sessions) | ~8.5 h |

**Sessions** (account dangvudinh; inputs: private dataset `dangvudinh/s6e11-lm-data`, the CSVs only):

- `s6e11-lm-rep-m42-n42` (cap 5 h): medium and distilgpt2 checks, benches and replicas.
- `s6e11-lm-s42-f01` (cap 9 h): s42 replica, then folds 0 and 1.

**Results.**

s42 (control; session `s6e11-lm-s42-f01`, fold 0 353 min incl. the 82-min replica, fold 1 394 min; log `work/logs/probe_s42.log`):

| | fold 0 | fold 1 |
|---|---|---|
| AUC (K=10 orders) | 0.94723 | 0.94963 |
| vs megayak (same seed 42) | −128 ± 53u | −105 ± 55u |
| stack gain, 0052 recipe (cross-fitted over folds 0-1) | −1.3 ± 1.5u | +0.5 ± 1.5u |
| eval curve (epochs 2/4/6/8, held-out subset) | .9443 .9459 .9463 .9459 | .9490 .9499 .9500 .9501 |

- Megayak's own seed on T4 fp16 lands 105-128u below megayak, like every other T4 rerun (s11, s12) and the public
  seed-7 rerun (−97u / −91u). Five reruns all below megayak by 90-230u: megayak's run is the outlier (seed luck
  or something in his environment, bf16 among them), not our T4 setup alone. m42 and n42 are judged against s42,
  which shares their environment.
- s42 adds nothing to the stack (both folds within 1.3u of zero). More GPT-2 small seeds: not worth a 5-fold run.

m42 (GPT-2 medium; replica 264 min, folds 0-1 over two sessions on two accounts: `dangvudinh/s6e11-lm-m42-f01`
epochs 1-7, then `dngnguyc/s6e11-lm-m42-f01-r2` from an exact resume handed over by output links; training 16.7 h
per fold plus 130 min of OOF scoring; log `work/logs/probe_m42.log`):

| | fold 0 | fold 1 |
|---|---|---|
| AUC (K=10 orders) | 0.93286 | 0.93706 |
| vs s42 (paired DeLong) | −1437 ± 140u (z −10.3) | −1258 ± 130u (z −9.7) |
| stack gain, 0052 recipe | −1.4 ± 2.2u | −1.7 ± 3.6u |
| eval curve (epochs 2/4/6/8) | .9441 .9442 .9390 .9307 | .9484 .9480 .9450 .9368 |

- **Rule: m42 rejected** (loses to s42 by ~10 SE on both folds; stack gain negative on both). Medium overfits the
  140k training rows from epoch 4 on under the megayak recipe (8 epochs, lr 5e-5); the eval curve shows it, but the
  rule fixed epoch 8 beforehand, so no earlier epoch is picked after the fact. Its epoch-2 eval matches s42's, so
  even a tuned schedule would at best tie the small model, which already adds nothing to the stack.

n42 (distilgpt2-natural; replica 127 min in `dangvudinh/s6e11-lm-rep-m42-n42`, folds 0-1 in
`dngnguyc/s6e11-lm-n42-f01`: training 6.7-7.1 h per fold plus 75-80 min of OOF scoring; log `work/logs/probe_n42.log`):

| | fold 0 | fold 1 |
|---|---|---|
| AUC (K=10 orders) | 0.94901 | 0.95044 |
| vs s42 (paired DeLong) | +178 ± 61u (z +2.9) | +81 ± 62u (z +1.3) |
| vs megayak's public OOF | +50 ± 49u | −24 ± 50u |
| stack gain, 0052 recipe | **+4.2 ± 2.4u** | **+2.8 ± 4.2u** |
| +n42 vs +s42 in the stack | +5.5 ± 2.6u | +2.3 ± 4.3u |
| eval curve (epochs 2/4/6/8) | .9440 .9456 .9471 .9477 | .9488 .9500 .9512 .9511 |

- **Rule: n42 promoted** (stack gain positive on both folds). The natural-text format and the smaller model beat
  GPT-2 small on the compact format on both folds, and the eval curve still rises at epoch 8 (no overfitting, unlike
  m42). The gain is small next to its SE, so the full 5-fold run decides it as a member (`keep --member` or not), with
  the same paired comparison against 0052 on all folds.
- Ledger: 0100 (s42, discard), 0101 (m42, discard), 0102 (n42, inconclusive = promoted), screen records with folds
  0-1 only (`log_screens.py`; no OOF arrays, as two folds cannot be blended).
- Full run: folds 2-4 plus test predictions for all five fold models (K=4 orders per test row), two sessions
  (`work/lm_kernels/s6e11-lm-n42-f23`, `s6e11-lm-n42-f4t`), ~9.6 h each; state fetched from the f01 session's links.

### Full 5-fold result (ledger 0103 member, 0104 stack; logs `work/logs/probe_n42_5fold.log`, `stack_0052_n42.log`)

| fold | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| n42 AUC | 0.94901 | 0.95044 | 0.95495 | 0.94934 | 0.94517 |
| vs megayak's public OOF | +50 ± 49u | −24 ± 50u | −114 ± 50u | −126 ± 52u | −121 ± 57u |
| stack gain, 0052 recipe (fit on the other 4 folds) | +4.3 ± 2.3u | +1.6 ± 3.1u | +1.1 ± 2.3u | −2.1 ± 3.6u | +0.3 ± 3.6u |

- 0104 = 0052 + n42 (`stack_plus.py`; `--check` reproduces 0052 to 5e-13): CV 0.952447, **+1.04u vs 0052, 4/5 folds,
  paired SE 1.0u** (seed-noise SE 4.1u, P(better) 0.60). Decided inconclusive: folds 2-4, which played no part in
  the promotion, give −0.2u. The screen's +4.2/+2.8u came mostly from choosing the best of three arms on folds 0-1.
- Every eval curve still rises at epoch 8 (folds 2/3/4: .9553, .9484, .9434), so the recipe did not overfit. n42
  is simply a weaker LM than megayak's public one (−115u on folds 2-4), and the stack already has four public LMs.
- n43 (seed 43, fill task in the f4t session): fold 0 trained to epoch 7.86 of 8, state saved there. Its eval curve
  (.9428 .9445 .9453 at epochs 2/4/6) runs *below* n42's on the same fold (.9440 .9456 .9471).
- Lesson: a screen that picks the best of several arms on two folds overstates the winner. The promote rule should
  require the full run's unseen folds to carry the gain, or price in the selection (a held-out fold for the decision).

**Follow-up (2026-11-20, studies/lm_coverage).** The LM channel was saturated before these screens started: in 0052's
pool the 4 public LMs together are worth +3.4u, a 5th and 6th LM (s11, n42) −1.0u in both pools. No more LM runs.
