# RTD-pretrained column-token transformer (backlog #22)

**Question.** Does a column-token transformer with label-free MLM + replaced-token-detection pretraining on
train+test (S6E10 9th / 11th, "Q-FT v2"; reports/series_recon_2026-11-16.md) add information that stack 0023
lacks?

**Setup.** `src/make_tokens.py`: every row = 24 column tokens (values seen >= 3 times keep their own token,
rarer ones share one of 256 quantile-bin tokens; tokens ordered by value, total vocab 44,728).
`src/train_rtd.py`: d256 L6 h8, QK-norm pre-LN, no positions; value + column + periodic-quantile embedding.
Pretraining: MLM (tied per-column softmax) + 5 x RTD (half marginal shuffle, half near-value id +/-1..3),
P_MASK = P_REP = 0.15, 3 h time budget on a T4 (56-57 epochs, cosine to 0.02x). Fine-tune per fold, fixed
epochs, body lr 1e-4 / head 10x, exponential decay to 0.1x. Kaggle: `kernels/rtd/make_kernel.py`, one seed per
T4, run on acc4 (bach7904) from the private dataset bach7904/s6e11-rtd-tokens (no competition join).
Logging: `src/assemble_rtd.py` (seed bag = mean of logits).

**Round 1** (`s6e11-rtd-a`, 2 seeds, 4 fine-tune epochs, ~6.5 GPU-h incl. both T4s):

| | CV | folds |
|---|---|---|
| seed 0 | 0.94064 | |
| seed 1 | 0.94428 | |
| 0030 bag | 0.94444 | 0.94186 0.94573 0.94986 0.94528 0.94123 |
| 0031 = 0023 + 0030 | 0.95238 | -1.5e-05 vs 0023, 1/5 folds, P(equiv @ ROPE) = 1.00 -> discard |

Spearman 0.93 with 0023 (TabPFN was 0.98), 0.92 with our LM, 0.91 with AO-ARM: the most diverse member we have
built, but too weak. The fine-tune overfits: per-fold val AUC peaks at epoch 1-2 (0.945-0.952) and falls by
epoch 4 (0.938-0.947).

**Round 2** (`s6e11-rtd-ft2`): same encoders (dataset bach7904/s6e11-rtd-enc-a, `make_kernel.py --init-from`),
no further pretraining, 2 fine-tune epochs. Note: the 2-epoch choice was read off round 1's held-out-fold
diagnostics (one mild selection on the scored folds).
