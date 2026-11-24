# Detective: a target-last GPT-2 classifier on GReaT text (2026-11-24)

**Question.** Every LM in the stack is target-first: it scores log q(x | y) under both labels and turns them around with
Bayes (the "Storyteller"). The S6E10 winner's write-up (work/s6e10_1st.txt) also ran the opposite reading, a
classifier that reads the whole row and names the label at the end (the "Detective", ~0.961 vs 0.9624 there). They
"read the same row in opposite directions, so they make different errors and stack nicely". The stack has no
target-last LM. Does one add to 0109 / 0135?

**Model** (`src/train_detective.py`). A row is GReaT text in a fresh random field order with the label last:
", amount_usd is 61.16, ..., is_fraud is True". distilgpt2, initialised from the n42 GReaT replica (trained on the 20k
original rows with the label anywhere, studies/replica_llr), fine-tuned on the fold's training part with a 2-way loss
(True vs False logit at the label position). Fixed recipe: 2 epochs, batch 32, AdamW lr 5e-5, 100-step warmup then linear
decay, fp16. The per-epoch probe on held-out rows is logged only, never used to choose anything.
Score: True-vs-False log-odds at the label position, mean over K = 8 random field orders (OOF) / K = 4 per fold model (test,
the mean of the five fold models).

**Runs** (dangvudinh, 2x T4): `kernels/detective/s6e11-detective-f01` = folds 0 and 1 (one per GPU), then folds 2-4.

**Gate (fixed before any result).** After folds 0-1: the fold screen (`studies/endgame_six/fold0_screen.py --fold k`: 0109's
pool with and without the member, 0052's C-bag cross-fitted over 10 random halves of the fold, paired DeLong). Run folds
2-4 if the mean gain over folds 0 and 1 is > 0. The 3 remaining folds cost ~7 GPU-hours of the ~60 dangvudinh has before
the deadline, so the bar is low; the 5-fold run decides.

**Decision on the full run (fixed before any result).** Log the member and `stack_plus.py` it onto 0109 (and 0135):
- keep if the mean gain is > 0 with >= 4/5 folds up;
- inconclusive if it is positive but under 2 SE;
- discard otherwise.

## Variant: the same GPT-2 trained with be_great's loss, label anywhere (fixed 11-24 23:10, before any result)

**Why.** The 2-way Detective learns from one token per row. The S6E10 winner's Detective was a GReaT LM (loss on every
token, the label at a random position) read label-last, and it scored close to their Storyteller. The output head is
tied to the input embeddings, so the 2-way readout above is exactly this LM's own label-last readout.

**Model** (`src/train_detective.py --loss any`). Same init (n42 replica), batch 32, lr 5e-5, warmup and linear decay,
fp16. 8 epochs: the recipe of 0103_lm-n42 and of the S6E10 fold models. Readouts from each fold model:
- label last, 8 OOF / 4 test orders, as the 2-way Detective (`anyw/oof_<f>.npy`);
- label first: log q(fields | label) under both labels, LSE over 8 OOF / 4 test orders (`anyw/tf_oof_<f>.npy`).

**Runs.** acc3 (chmchm1201, at the user's direction, from a private dataset copy), 2x T4: `kernels/detective/s6e11-anyw-f01`
and `-f23` in parallel (~8.7 h each), then fold 4. All five folds run at once, with no fold gate: a 10-24 h TPU queue
or a gate would push the result past the deadline.

**Decision (fixed before any result).** Log both readouts as members. `stack_plus.py` adds both to 0109 together. Keep
if the mean gain is > 0 with >= 4/5 folds up; inconclusive if it is positive but under 2 SE; discard otherwise. Each
readout alone is a diagnostic.

## Results

**Folds 0-1** (`kernels/detective/s6e11-detective-f01`, dangvudinh 2x T4, 2.67 GPU-h; one fold per T4, ~205 rows/s
training, 46-48 min per epoch). Fold screen (`work/logs/detective_f01_screen.log`):

| fold | probe AUC ep 1 / ep 2 (K 2, logged only) | OOF AUC (K 1 / 2 / 4 / 8) | closest pool member (rho) | unique share | stack gain |
|---|---|---|---|---|---|
| 0 | 0.93862 / 0.94167 | 0.94137 / 0.94178 / 0.94202 / 0.94208 | q17_daoviet_gpdvae (0.958) | 0.053 | +6.75 +/- 4.13u (z +1.64, 9/10 halves up) |
| 1 | 0.94321 / 0.94561 | 0.94614 / 0.94624 / 0.94627 / 0.94635 | bank_realmlp_v1 (0.952) | 0.044 | -1.83 +/- 1.13u (z -1.62, 2/10 halves up) |

- **Gate:** mean gain over folds 0 and 1 = +2.46u > 0, so folds 2-4 run (`s6e11-detective-f23`, then fold 4).
- As a single model it is ~0.005 below the target-first LMs (0103_lm-n42 0.9497, public Storytellers 0.9500-0.9502).
- Field orders barely matter: K 8 vs K 1 adds +0.0007 / +0.0002. Extra-order passes are not worth GPU time.
- The probe still rose from epoch 1 to epoch 2 (+0.003 / +0.0024), so the fixed 2 epochs probably underfit; the
  recipe stays fixed for this member.
