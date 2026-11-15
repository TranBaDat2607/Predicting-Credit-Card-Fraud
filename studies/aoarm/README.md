# AO-ARM: a from-scratch any-order generative transformer

**Question.** In S6E10 the winning models were generative P(x | y) models. The 4th-place one was an any-order
autoregressive transformer trained from scratch and pretrained on all rows, test included. Does a model like that
add signal beyond the 0007 stack, whose public members already include five target-first GPT-2 LMs?

**Model** (`src/train_aoarm.py`):
- Tokens: decimal columns become fixed-width digit tokens (most significant digit first); every other column is one
  token per value.
- Each row is read in a random column order, with digits staying in order inside each column. At each step the
  model sees the previous token, that token's slot and the next slot.
- Logits are masked to the tokens that are valid for the next slot.
- Pretraining: label-free, on train + test, with an "unknown" label token.
- Fine-tuning: on the fold's training rows, with the label token set.
- Score: log P(x | y) for each label, logsumexp over K random orders (K = 8 for OOF, 4 for test), then Bayes with
  the fold's training prior.
- Architecture: pre-LN, 6 layers, AdamW with OneCycle, fp16 on a Kaggle T4.

**Screens** (fold 0 only, Kaggle 2×T4; the curve uses 2 orders on a fixed validation subsample):

| run | d | fine-tune epochs | fold-0 AUC (K=8) | curve peak |
|---|---|---|---|---|
| screen 1, pretrained | 256 | 16 | 0.94658 | |
| screen 1, no pretraining | 256 | 16 | 0.94630 | |
| screen 2, pretrained | 256 | 40 | 0.94320 | 0.94623 @ ep 12 |
| screen 2, pretrained | 384 | 24 | 0.94164 | 0.94654 @ ep 12 |

The public target-first LMs score 0.9475–0.9492 pooled.

Learning curves (screen 2):
- d256: .9437 .9459 **.9462** .9452 .9462 .9460 .9453 .9437 .9425 .9424 (epochs 4, 8, …, 40)
- d384: .9442 .9463 **.9465** .9444 .9431 … (epochs 4, 8, …, 24)

The training loss per token kept falling to the end (d256 1.4523, d384 1.4518), but validation AUC peaked around
epoch 8–12 and then declined. The model is not undertrained: it overfits the fine-tuning rows. A wider model does
not raise the peak.

**Stack check** (`work/probe_fold0_member.py`: on fold-0 rows, a two-half cross-fitted LR stack of the 0007 "all"
set with and without the new member, over 10 random splits): the screen-1 members changed the stack by −8e-06
(pretrained) and +6e-06 (no pretraining). Their Spearman correlation with megayak's LM is 0.96.
The screen-2 members (`work/logs/probe_fold0_screen2.log`):
- d384 × 24 epochs: Spearman 0.928 with megayak's LM, +4.2e-05 ± 0.5e-05 (10/10 splits).
- d256 × 40 epochs: Spearman 0.939, +0.5e-05.

The overtrained d384 model is weaker alone but less correlated with the LMs, so it adds a little. The ± covers
only the split noise on one fold's rows, not fold-to-fold or seed noise. Even at face value, +4e-05 is a fifth of
the ROPE (2e-04) and about 1% of the gap to 3rd place (+0.0028).

**Decision.** Not promoted. A full five-fold d384 run costs about 4.5 quota-hours, nearly all the main account has
left (4.8 h); the best case is +4e-05 nested, too small to submit under the ROPE. The AO-ARM family is saturated: it peaks about 0.001–0.003 below the public LMs, and even our own
GPT-2 LM, which matches them (0016, 0.94910), adds nothing to the stack (0017, −2.2e-05). No full five-fold run.
Cost: screen 1 0.86 GPU-h, screen 2 1.70 GPU-h (main account).

**Follow-up: full five-fold run** (folds 1-4: kernel aoarm-d384-e24-f1to4-train, 3.37 GPU-h on the main account's
expiring quota). 0018 has five-fold CV 0.94407 (folds 0.94164 / 0.94405 / 0.94845 / 0.94562 / 0.94096). The stack
0019 = 0007 + 0018 reaches nested 0.95235 vs 0.95233: +2.3e-05, 4/5 folds, paired SE 3.4e-05, t = 0.67. That is
practically equivalent at the ROPE (P = 1.00), so both are discarded and nothing was submitted. The fold-0 screen
gain of +4.2e-05 halved at full scale.

