# Replica LLR: the generator's own likelihood ratio, from a replica trained only on the original rows (2026-11-24)

**Question.** The synthetic rows were sampled from a GReaT-style LM fine-tuned on the 20k original rows (339 frauds),
label first, at temperature ~0.7 (studies/deep_mining). Every member in the stack learns q(x | y) from the synthetic
samples (9.4k frauds per training fold). A replica of the generator itself (distilgpt2, GReaT's natural text, label
anywhere in a fresh field order, trained on the original rows only) gives an estimate of q(x | y) that never saw a
synthetic label. Its errors come from replica-vs-generator mismatch, not from the synthetic samples. Does its
likelihood ratio add to 0109? This was the one generator idea left untested (backlog #31: "Replica LLR not run").

**Replica.** The n42 replica of studies/lm_generator: distilgpt2, natural format (`col is value`, fields in a fresh
random order, the label as one more field), 60 epochs on the 20k original rows, batch 16, lr 5e-5, seed 42
(`work/lmstate/s6e11-lm-rep-m42-n42/lm/ckpt/n42/replica_b0_l0_n1_distilgpt2.pt`, trained 11-18 on dangvudinh).

**Score.** For a row x and K random field orders: log q(fields | "is_fraud is <label>") under both labels, at sampling
temperature T (log-softmax of logits / T), log-sum-exp over orders, difference = the LLR. It uses no synthetic
label, so the OOF value of a train row is honest without folds (`src/score_replica.py`).

**Proof of concept (CPU, fold 0).** All 2,337 fold-0 positives + 10,000 random fold-0 negatives (AUC is unbiased under
negative subsampling), K = 2 orders, T in {1.0, 0.7, 0.55}, each with and without the column-name tokens. Screen = `studies/replica_llr/screen_subset.py`: 0109's pool
(0023's 108 + 0106-0108) with and without the column, 0052's C-bag cross-fitted over 10 random halves, paired DeLong.

**Gate (fixed before any result).** Primary variant: T = 0.7 (the measured generator temperature), log-sum-exp over orders.
Promote to the full GPU run (all train + test rows, K = 8, dangvudinh 2x T4) if its fold-0 gain is > 0.
- First draft (same day, before any result): "> 0 with z >= 1". Loosened before any number came in, for two reasons:
  - the CPU screen (10k negatives, 2 orders) has little power;
  - the full run costs ~7 of the ~60 GPU-hours dangvudinh has before the deadline (30 h now, 30 h after the 11-28 reset).
- The 5-fold run below is the real test.
- 11-24 20:10 (+07), before any screen number: the full GPU run was pushed without waiting for the CPU screen. The user
  asked that experiments run on GPU first. dangvudinh runs two GPU sessions at once and its 25 h of quota expire on 11-28,
  so the gate no longer saves anything. The screen stays a diagnostic. The full-run rule below decides.
- 11-24 20:35: the CPU screen was stopped at the user's request, 0.8 of the way through its first order. It saved no
  result (it saves once per finished order), so no number was ever read. The GPU run covers fold 0 with every row and
  8 orders.
- The other temperatures and the values-only variant ("v": no column-name tokens, i.e. a uniform field-order prior) are
  diagnostics. If one of them is chosen for the full run, that choice was made on fold 0, so only folds 1-4 count as
  evidence for it.

**Full-run decision (fixed before any result).** Log the member and `stack_plus.py` it onto 0109 (and 0135). Keep if the mean
gain is > 0 with >= 4/5 folds up; inconclusive if it is positive but under 2 SE; discard otherwise.

## Results

(pending)
