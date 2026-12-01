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

**Runs** (GPU account B, 2x T4): `kernels/detective/s6e11-detective-f01` = folds 0 and 1 (one per GPU), then folds 2-4.

**Gate (fixed before any result).** After folds 0-1: the fold screen (`studies/endgame_six/fold0_screen.py --fold k`: 0109's
pool with and without the member, 0052's C-bag cross-fitted over 10 random halves of the fold, paired DeLong). Run folds
2-4 if the mean gain over folds 0 and 1 is > 0. The 3 remaining folds cost ~7 GPU-hours of the ~60 GPU account B has before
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

**Runs.** GPU account C (at the user's direction, from a private dataset copy), 2x T4: `kernels/detective/s6e11-anyw-f01`
and `-f23` in parallel (~8.7 h each), then fold 4. All five folds run at once, with no fold gate: a 10-24 h TPU queue
or a gate would push the result past the deadline.

**Decision (fixed before any result).** Log both readouts as members. `stack_plus.py` adds both to 0109 together. Keep
if the mean gain is > 0 with >= 4/5 folds up; inconclusive if it is positive but under 2 SE; discard otherwise. Each
readout alone is a diagnostic.

## Results

**Folds 0-3** (`kernels/detective/s6e11-detective-f01` and `-f23`, GPU account B 2x T4, 2.67 + 3.60 GPU-h; one fold per T4, ~205 rows/s
training, 43-48 min per epoch). Fold screens (`work/logs/detective_f01_screen.log`, `detective_f23_screen.log`; folds 2-3 are diagnostics, the gate was folds 0-1):

| fold | probe AUC ep 1 / ep 2 (K 2, logged only) | OOF AUC (K 1 / 2 / 4 / 8) | closest pool member (rho) | unique share | stack gain |
|---|---|---|---|---|---|
| 0 | 0.93862 / 0.94167 | 0.94137 / 0.94178 / 0.94202 / 0.94208 | q17_daoviet_gpdvae (0.958) | 0.053 | +6.75 +/- 4.13u (z +1.64, 9/10 halves up) |
| 1 | 0.94321 / 0.94561 | 0.94614 / 0.94624 / 0.94627 / 0.94635 | bank_realmlp_v1 (0.952) | 0.044 | -1.83 +/- 1.13u (z -1.62, 2/10 halves up) |
| 2 | 0.94231 / 0.94848 | 0.94870 / 0.94885 / 0.94869 / 0.94870 | bank_realmlp_rawdig (0.953) | 0.039 | +0.71 +/- 2.95u (z +0.24, 9/10 halves up) |
| 3 | 0.94364 / 0.94580 | 0.94436 / 0.94468 / 0.94481 / 0.94477 | bank_realmlp_v1 (0.948) | 0.059 | -1.82 +/- 1.40u (z -1.30, 3/10 halves up) |

- **Gate:** mean gain over folds 0 and 1 = +2.46u > 0, so folds 2-4 run (`s6e11-detective-f23`, then fold 4).
- As a single model it is ~0.005 below the target-first LMs (0103_lm-n42 0.9497, public Storytellers 0.9500-0.9502).
- Field orders barely matter: K 8 vs K 1 adds +0.0007 / +0.0002. Extra-order passes are not worth GPU time.
- The probe still rose from epoch 1 to epoch 2 (+0.003 / +0.0024), so the fixed 2 epochs probably underfit; the
  recipe stays fixed for this member.

- **Folds 2-3 screens** (diagnostic): +0.71u and -1.82u. Over four folds: mean +0.95u, 2/4 up. The closest pool
  members are the RealMLP banks (rho ~0.95): read label-last, the GPT-2 behaves like one more discriminative NN.
  Fold 4 runs in `kernels/detective/s6e11-detany-f4` (GPU account B, with the anywhere model's fold 4); the 5-fold
  stack test decides.

**Anywhere variant, folds 0-3** (`kernels/detective/s6e11-anyw-f01`, `-f23`, GPU account C 2x T4; 8 epochs at 44-48 min each,
readouts ~2.9 h). Fold screens (`work/logs/anyw_screen_f01.log`, `anyw_screen_f23.log`; diagnostics: no fold gate):

| fold | label-last OOF | label-first OOF | target-first LMs on the fold (0103 / 0133 / 0134) | both readouts | label-last | label-first |
|---|---|---|---|---|---|---|
| 0 | 0.94088 | 0.94510 | 0.94901 / 0.94846 / 0.94926 | -0.83 +/- 2.17u | +0.41 +/- 1.66u | -1.34 +/- 1.44u |
| 1 | 0.94457 | 0.94854 | 0.95044 / 0.95005 / 0.94993 | -2.87 +/- 1.92u | -2.73 +/- 1.72u | -0.18 +/- 0.74u |
| 2 | 0.94819 | 0.95131 | 0.95495 / 0.95557 / 0.95545 | -0.61 +/- 2.42u | -0.31 +/- 1.88u | -0.17 +/- 1.46u |
| 3 | 0.94396 | 0.94716 | 0.94934 / 0.95020 / 0.94990 | -3.65 +/- 3.28u | -1.10 +/- 2.83u | -2.68 +/- 1.61u |

- Label-last, the be_great LM is just below the 2-way Detective on every fold (-0.0008 to -0.0018). Eight epochs of LM
  loss do not beat two epochs of the 2-way loss at reading the label last.
- Label-first, it is 0.0015-0.0042 below the dedicated target-first LMs. The label sits first in only 1 of 24 positions
  during training.
- The pre-registered candidate (both readouts together) is negative on all four folds, mean -2.0u. Fold 4 runs in
  `s6e11-detany-f4`; the 5-fold stack test decides.

## 5-fold results (11-25; fold 4 from `kernels/detective/s6e11-detany-f4`, stopped at its 10 h cap with every file saved)

| member | CV | folds 0-4 |
|---|---|---|
| 0146 Detective (2-way, label last) | 0.94432 | 0.94208 / 0.94635 / 0.94870 / 0.94477 / 0.94014 |
| 0147 anywhere LM, label-last readout | 0.94294 | 0.94088 / 0.94457 / 0.94819 / 0.94396 / 0.93735 |
| 0148 anywhere LM, label-first readout | 0.94691 | 0.94510 / 0.94854 / 0.95131 / 0.94716 / 0.94266 |

| stack (pre-registered test) | CV | gain | folds up | fold-paired t | row-sampling z | z with seed noise | decision |
|---|---|---|---|---|---|---|---|
| 0149 = 0109 + 0146 | 0.952524 | +1.53u | 5/5 | 2.27 | ~1.0 | 0.34 | keep (member) |
| 0150 = 0109 + 0147 + 0148 | 0.952524 | +1.68u | 4/5 | 2.39 | ~1.1 | 0.36 | keep (member) |
| 0151 = 0135 + 0146 | 0.952570 | +1.64u | 5/5 | 2.23 | ~1.1 | 0.37 | keep (member) |

- The rule as these studies apply it (mean > 0, >= 4/5 folds up, fold-paired t >= 2) is met by all three. The
  row-sampling SE (influence-function CLT over 700k rows, 1.5e-05) gives z ~1, and kgkit's seed-noise SE z ~0.35.
  kgkit's verdict is inconclusive, so the accepted baseline stays 0109. The members are kept for the ensemble.
- The fold screens were negative for the anywhere model on folds 0-3 (mean -2.0u) but the 5-fold test is +1.68u.
  The screen fits the stacker on half a fold (70k rows), so it charges each extra column far more fit noise than the
  full stack does (560k rows). It is too strict to rank weak members.

## Combined candidate (fixed 11-25 18:00 +07, before the run)

0152 = 0135 + every LM-family member whose own 5-fold stack test was positive: replica 0136, n42 LM 0103,
Detective 0146, anywhere readouts 0147 + 0148. It replaces 0151 / 0143 as the pick-1 candidate only if its gain
vs 0135 beats the best single addition (+1.82u, 0143) with >= 4/5 folds up. The members were chosen on these folds,
so its CV gain is optimistic by the selection. The finals go through `kgkit final pick` and the user's choice.

**Leave-one-out of 0152** (diagnostic, ledger 0154-0158): what each member adds inside 0152.

| member | adds | folds up | fold t |
|---|---|---|---|
| replica LLR 0136 | +2.47u | 4/5 | 1.71 |
| n42 target-first LM 0103 | +1.71u | 4/5 | 1.42 |
| anywhere, label-first 0148 | +1.10u | 4/5 | 2.27 |
| anywhere, label-last 0147 | +0.72u | 3/5 | 1.35 |
| Detective 0146 | +0.36u | 3/5 | 0.59 |

The five shares sum to +6.4u, close to the +6.0u total. The gain is spread across members and does not come from
one of them. Inside 0152 the Detective adds little: the anywhere model's label-last readout already holds most of
what it brings. A second Detective seed is not worth GPU time. The replica, the cheapest family to retrain, carries
the largest share.

## Semi-supervised anywhere LM (fixed 11-26 01:32 +07 in commit dc6ebb9, before any run)

**Why.** The anywhere LM (0147/0148) learns the generator's rows with the label as one more field. Its held-out probe
still rises at epoch 8 on every fold (+3 to +4e-4 from epoch 6 to 8), so it is short of data or steps. 440k rows per fold
come from the same generator but carry no usable label: the held-out fold and the test rows. In be_great's format a
row without a label is simply its 24 fields, so the LM can train on them (semi-supervised; no label of theirs is ever
read). That is a data view no member has: every LM in the pool, public or own, trains on the labelled rows only. The
prior is low (every LM-family improvement so far stayed under +1u in the stack), but the quota would otherwise expire.

**Run.** `src/train_detective.py --loss any --unlab 0.3`: each epoch = the 4 training folds (labelled) + a fresh random
30% of the held-out fold + test rows (no label field). Seed 43 (0147/0148 used 42), replica r42 init, 8 epochs, batch
32, lr 5e-5 (as 0147/0148). Readouts: label-last 4 orders per OOF row / 2 per test row, label-first 4 / 2 (0147/0148
used 8 / 4; order noise is under 10u for one LM, studies/lm_coverage B). Kernels `kernels/detective/s6e11-anyssl-f01`,
`-f23`, `-f4` (2x T4 each, ~9 h). On fold 4 the second T4 trains the same seed without the unlabeled rows
(`anyw_ctl/`), as a one-fold control of the semi-supervised effect.

Accounts (the user's choice, 11-26 02:00 +07): `-f01` on GPU account C (pushed 11-25 19:00 UTC, running); `-f23` and
`-f4` rebuilt unchanged for GPU account D (its own copy of the bundle) because GPU account B has 1.4 GPU-h until the 11-28
reset. If GPU account D queues them as on 11-24/25, they go back to GPU account B after the reset.

Throughput on GPU account C (steps 2000-6000 of epoch 1): GPU0 (fold 0) 170 rows/s, GPU1 (fold 1) 190 rows/s, so an epoch
(560k labelled + 132k unlabeled rows) takes 68 / 61 min. With readouts at ~600 row-orders/s (the 11-24 anywhere runs),
fold 1 ends at ~9.75 h of its 10.5 h cap, while fold 0 ends training at ~9.25 h and its label-first OOF at ~10.3 h. Its
label-first test readout (the last file) will likely be cut at the cap. The trainer keeps the epoch-8 state and skips
existing files, so a resumed session reads out only what is missing: on GPU account C's remaining ~0.7 h, or else the fold-0
label-first test value is the mean of the other four fold models (OOF unaffected). For GPU account D the cap is raised to
11.8 h (2 x 11.8 of its 30 h), and in `-f4` the semi-supervised fold runs on the faster second T4 (`--unlab0 0
--out0 anyw_ctl`). Neither changes the experiment.

Pushed (11-25 UTC): `-f01` on GPU account C at 19:50; `-f23` on GPU account D at 20:25 (queued, deleted and re-pushed at once, then
running); `-f4` on GPU account D at 20:35 with `kgkit gpu push --force`, approved by the user: kgkit counted GPU account C's running 10.5 h
against GPU account D (issue #147) and saw 8.2 h plannable, while Kaggle's own figure was 18.2 h.

**Members.** As 0147 / 0148 (`studies/detective/assemble.py`): label-last log-odds (mean over orders) and label-first
LLR (LSE over orders), test = mean of the 5 fold models.

**Test.** 0152 + both new readouts against 0152 (`stack_plus.py`). Keep, i.e. rebuild 0152 and its hedge, submit them
and ask the user about the finals, if the mean gain > 0 with >= 4/5 folds up and fold-paired t >= 2. Inconclusive if it
is positive but under that; discard otherwise. Diagnostics: single AUCs against 0147 / 0148; fold 4 with and without the
unlabeled rows; the probe curves.

### Result (11-26): inconclusive, not pooled

All five folds ran to the end. On GPU account C, fold 0's label-first OOF was written ~4 min before the 10.5 h cap; its
label-first test readout was cut, so that member's test is the mean of fold models 1-4 (`assemble.py --fill-test`, as
planned; OOF unaffected). 32.3 GPU-h in all (GPU account C 10.5, GPU account D 11.3 + 10.5).

| member | CV | folds | vs the seed-42 counterpart (K 8) |
|---|---|---|---|
| 0163 label last (K 4) | 0.943062 | 0.94144 0.94414 0.94857 0.94366 0.93807 | +11.8u vs 0147, 3/5 folds |
| 0164 label first (K 4) | 0.946612 | 0.94497 0.94824 0.95123 0.94604 0.94285 | -29.5u vs 0148, 1/5 folds |

- **Test:** 0165 = 0152 + 0163 + 0164: CV 0.952614, **+0.27u, 4/5 folds, fold-paired t 0.42** (keep needs t >= 2);
  practically equivalent (ROPE P 1.00). Inconclusive by the rule fixed above. No second seed: even a doubled effect
  stays inside the noise. Finals unchanged (0152 + 0153).
- **Fold-4 control** (same seed 43, no unlabeled rows): SSL minus control -1.2e-4 (label last), +4.6e-4 (label first).
  Two seeds without SSL differ by +9.0e-4 / -3.6e-4 on the same fold. Rank correlation SSL-control 0.9917,
  control-seed 42 0.9921: the unlabeled rows move the model about as much as a new seed does.
- **Probe curves** (SSL seed 43 minus seed 42, same epoch): -6 to +13e-4, no consistent sign.
- **Reading:** the 440k extra rows without a label do not help either label readout. Whatever keeps the probe
  rising at epoch 8, more unlabeled rows from the generator do not supply it.

```sh
python studies/detective/assemble.py --dirs 'data/ext/kout-s6e11-anyssl-*/anyw' --loss any --epochs 8 --readout last \
    --seed 43 --unlab 0.3 --name anyssl_last_d43 --parent 0147_anyw-last-d42            # 0163
python studies/detective/assemble.py --dirs 'data/ext/kout-s6e11-anyssl-*/anyw' --loss any --epochs 8 --readout tf \
    --seed 43 --unlab 0.3 --fill-test --name anyssl_tf_d43 --parent 0148_anyw-tf-d42    # 0164
python studies/lm_generator/stack_plus.py --name stack_0152_ssl --add <0152's ten> --add 0163_anyssl-last-d43 \
    --add 0164_anyssl-tf-d43 --parent 0152_stack-0135-lm5                               # 0165
```

## Longer anywhere LM (fixed 11-26 before any run; waits for the user's go-ahead and the 11-28 quota reset)

**Why.** The seed-42 anywhere LM's held-out probe still rose from epoch 6 to 8 on every fold (+4.4, +6.5, +11, +4.9,
+4.8e-4), while the learning rate decayed to zero at epoch 8. The semi-supervised run (above) showed that more rows
without a label do not help. This tests whether more passes over the labelled rows do.

**Run.** Each fold trains on from 0147/0148's final weights (`det_<f>.pt` in the original kernels' outputs) for
epochs 9-16: `src/train_detective.py --init-from det_<f>.pt --init-epoch 8 --epochs 16`. Finished runs keep no
optimizer state, so AdamW starts fresh; the learning rate warms up again over 100 steps to 2.5e-5 (the 16-epoch
schedule at its midpoint) and decays to 0 at epoch 16. Seed 42 and readouts K 8 OOF / 4 test for both readouts,
the same orders as 0147/0148, so the new members differ from them only by the extra training. Kernels (built, not
pushed): `kernels/detective/s6e11-anyw16-f01` and `-f23` on GPU account C (they attach its kernels `s6e11-anyw-f01` /
`-f23`), `-f4` on GPU account B (attaches `s6e11-detany-f4`); 2x T4, ~9.5 h each, output folder `anyw16/`.

**Members.** As 0147 / 0148, from `anyw16/`.

**Test.** 0152 with 0147 / 0148 replaced by the two 16-epoch readouts, against 0152 (`stack_plus.py`). Keep (rebuild
0152's hedge, submit both, ask the user about the finals) if mean gain > 0 with >= 4/5 folds up and fold-paired
t >= 2; inconclusive if positive but under that; discard otherwise. Diagnostics: single AUCs against 0147 / 0148
(paired per fold, same orders); the probe curve over epochs 9-16; 0152 + both readouts added instead of replacing.
