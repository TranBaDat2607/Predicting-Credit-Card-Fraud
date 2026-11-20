# Do the four public LMs already cover what a target-first LM can add? (2026-11-20)

**Question (user).** Before training another LM (n42 was the last, n43 is at epoch 7.86 of fold 0), check whether the
four public LMs in the stack already cover everything an LM can add, instead of training new ones in the hope that
they find something the four missed.

**LMs** (all five folds): the four public members of 0023/0052, plus our own s11 and n42.

| tag | model, format | source |
|---|---|---|
| megayak | GPT-2 small, compact | megayak's public run (seed 42, laptop GPU, bf16) |
| s7 | GPT-2 small, compact | goodpjw2008's rerun of megayak's code, seed 7 |
| masaya | GPT-2 small, natural text | masayakawamata |
| s2026 | GPT-2 small, natural text | goodpjw2008, same code as masaya, seed 2026 |
| s11 | GPT-2 small, compact | own, 0016 (megayak's code, T4 fp16) |
| n42 | distilgpt2, natural text | own, 0103 |

Per-order arrays (log p(row | y) for K = 10 column orders): s11 and n42 on all folds, s42 and m42 (GPT-2 medium) on
folds 0-1, s12 on fold 0.

**Method** (`lm_coverage.py`, 1u = 1e-5 AUC; logs `work/logs/lm_coverage_{ac,b,c_clean,stack}.log`):

- **A. Single models.** AUC, rank correlation, and the AUC of the average of k LMs over all subsets, extrapolated
  with AUC(k) = A_inf − b/k to an infinite number of seeds.
- **B. Order noise.** AUC of the log-sum-exp over k of the 10 scored column orders, extrapolated the same way.
- **C. What is left of each LM once the rest of the pool is known.** OLS of the LM's logit-rank on the pool's non-LM
  members. R² gives its shared share; the residual is its LM-specific part. The correlation of these residuals
  between LMs splits the LM-specific part into signal shared by all LMs and noise of one run. The Spearman-Brown
  reliability k·r / (1 + (k−1)·r) gives how much of the shared part a k-LM average already carries.
- **D. Stack value.** The exact 0052 recipe (C-bag of exact-Newton L2 logistic fits at 0023's five C, logit-rank z
  members, outer 5-fold) refitted on the 104 non-LM members of 0023 plus every subset of the six LMs (64 configs).
  The clean pool (also without goodpjw2008's two wide stacks) gets 15 configs. G(T) is subset T's gain over no LM.
  G(k) is its mean over subsets of size k. M(k) is the mean gain of adding one LM to a k-subset. The fit
  G(k) = G_inf · k·r / (1 + (k−1)·r) is what more seeds give if they only average out run noise.

## Results

### A. Single models: the LM average has room, measured alone

| | megayak | s7 | masaya | s2026 | s11 | n42 |
|---|---|---|---|---|---|---|
| fold-mean AUC | 0.95045 | 0.94944 | 0.95005 | 0.95017 | 0.94912 | 0.94978 |

- **Average of k LMs** (mean over subsets): k=1 0.94984, k=2 0.95060, k=4 0.95098, k=6 0.95110.
  - The 4 public LMs average to 0.95108.
  - The 1/k fit gives an infinite-seed average of 0.95136, +28u over the 4 public.
  - Compact seeds alone (folds 0-1, up to five seeds) agree: +26u / +34u beyond all seeds at hand.
- **Clusters.** Rank correlations are 0.972-0.991, in two groups:
  - {megayak, masaya, s2026, n42}: 0.980-0.991;
  - the T4-type compact reruns {s7, s11}: 0.985 with each other, 0.972-0.981 with the rest.
  - megayak correlates more with the natural-text runs than with reruns of its own code.

### B. Order noise is small

| run | 1 → 10 orders | 10 → ∞ orders (1/k fit) |
|---|---|---|
| s11 | +68u | +7.7u |
| n42 | +60u | +5.8u |
| s42 | +76u | +9.2u |
| s12 | +77u | +7.9u |
| m42 (overfit) | +184u | +17.5u |

Rescoring with more orders would move a single LM by under 10u, a quarter of what more seeds give (A).

### C. Little of an LM is not already in the pool

| | megayak | s7 | masaya | s2026 | s11 | n42 |
|---|---|---|---|---|---|---|
| unique share vs the 104-member pool | 0.36% | 3.2% | 1.2% | 2.1% | 3.4% | 2.6% |
| ... vs pool + the other 5 LMs | 0.08% | 2.1% | 0.26% | 1.3% | 2.3% | 2.0% |
| unique share vs the clean pool (102, no wide stacks) | 3.7% | 4.3% | 4.2% | 3.9% | 4.6% | 3.7% |

- **The wide stacks hold megayak and masaya.** Removing goodpjw2008's wide stacks raises megayak's unique share
  tenfold (0.36% → 3.7%) and masaya's 3.5x (1.2% → 4.2%), the other four 1.3-1.9x.
- **Residual correlations, clean pool.** natural pair 0.79, s7-s11 0.67, n42 with the natural pair 0.62-0.64,
  compact x natural 0.47.
  - So roughly half of each LM-specific part is shared with the other LMs (more within a format), and the rest is
    noise of one run.
  - n42 (another base model) shares as much with the natural-text runs (0.62-0.64) as compact reseeds share with each
    other (0.54-0.67): a reseed's worth of new signal, not a new kind.
- **Reliability.** The 4 public LMs already carry 0.84 of the shared LM-specific part in the clean pool (r = 0.56)
  and 0.76 in the full pool (r = 0.44). Six LMs carry 0.88 / 0.83, infinitely many 1.00.

### D. Stack value: saturated by the fourth LM, in both pools

Check: the pool plus the 4 public LMs reproduces 0052's fold AUCs exactly (max difference 0.0000u). Paired DeLong
SEs, folds combined (logs `work/logs/lm_coverage_d.log`, `lm_coverage_d_clean.log`).

| contrast | full pool (= 0052's) | clean pool (no wide stacks) |
|---|---|---|
| 4 public LMs vs no LM (their total value) | +3.4 ± 4.7u (3/5) | **+46.6 ± 10.4u (5/5)** |
| all 6 LMs vs no LM | +2.4 ± 5.1u (3/5) | +45.6 ± 10.6u (5/5) |
| **all 6 vs the 4 public** (+ s11 + n42) | **−1.0 ± 1.4u (1/5)** | **−1.0 ± 1.5u (1/5)** |
| 4 public + n42 vs 4 public (= 0104 vs 0052) | +1.0 ± 1.4u (4/5) | +1.2 ± 1.4u (4/5) |
| 4 public + s11 vs 4 public | −2.2 ± 0.5u (1/5) | −2.2 ± 0.6u (1/5) |

**Each LM given the other five:**

| | megayak | s7 | masaya | s2026 | s11 | n42 |
|---|---|---|---|---|---|---|
| full pool | +0.3 ± 1.4u | +0.3 ± 0.6u | −1.4 ± 1.0u | +0.2 ± 1.4u | −2.1 ± 0.5u | +1.2 ± 1.3u |
| clean pool | +2.2 ± 2.3u | +0.2 ± 0.6u | +0.6 ± 2.2u | +0.5 ± 1.6u | −2.2 ± 0.5u | +1.2 ± 1.4u |

**Saturation curve, full pool** (all 64 subsets). G(k) is the mean gain over no LM; M(k) is the mean gain of adding
one more LM to a k-subset.

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| G(k) | 0 | +2.2u | +2.9u | **+3.0u** | +2.9u | +2.7u | +2.4u |
| M(k) | +2.2u | +0.7u | +0.2u | −0.1u | −0.2u | −0.3u | |

**Clean pool** (k = 0, 1, the 4 public, 5, 6):

| k | 0 | 1 | 4 (public) | 5 | 6 |
|---|---|---|---|---|---|
| G(k) | 0 | +29.1u (12.6 to 38.2) | **+46.6u** | +45.2u (43.5 to 47.8) | +45.6u |

- **The LM family is worth ~47u, and the wide stacks already carry ~43u of it.** Without goodpjw2008's wide stacks,
  the 4 public LMs add +46.6u (5/5). With them, as in 0052, the same 4 add +3.4 ± 4.7u. The per-fold swing there
  (−20u to +17u) is most likely the stack trading LM weight against the wide stacks, which contain megayak and
  masaya (C).
- **The 4 public LMs already take all of it.** In both pools, the 5th and 6th LMs give −1.0u (1/5 folds up).
  - In the full pool, one more LM is worth −0.1u to −0.3u on average from the 4th on.
  - In the clean pool, the rise from 1 to 4 LMs fits Spearman-Brown with r = 0.556. That is the residual correlation
    measured independently in C (0.558): the first four LMs gain by averaging out run noise in the LM-specific part.
    After four, the measured points are flat, below that curve's +0.8u per extra LM.
- **Another LM is not free.** A weaker run hurts: s11 costs −2.2 ± 0.5u in both pools.
  - The cost is there at every C of the bag. On fold 0 it runs from −4.3u at C = 1 to −7.9u at C = 0.003
    (`work/logs/lm_coverage_s11_byC.log`). The fits give s11 a positive weight (+0.09 to +0.13) that the scored fold
    does not repay, most on fold 0, where its fold model is weakest (−229u vs megayak).
  - A run as good as n42 gives +1.0 to +1.2 ± 1.4u. 0104 already showed that gain as −0.2u on the folds that played
    no part in choosing it.
- **The alone-vs-stack gap.** Alone, an infinite LM average would score +28u over the 4 public LMs' average (A). In
  the stack, the fitted ceiling (+3.35u over no LM, all 64 subsets) is already reached by 0052 (+3.44u). The stack
  uses only the LM-specific part, and the rest of the pool holds the shared part.

This reproduces an earlier probe that was never written up: `work/lm_loo_stack.py` gave −3.4u ± 4.7u for 0052
without its 4 LMs.

## Answer

**Yes: the four public LMs, together with the wide stacks that already contain two of them, cover what this LM family
can add to the stack.**

- Two more LMs, one of them a different base model, change the stack by −1.0u in both pools.
- The expected value of one more LM is about 0 in 0052's pool (−0.3u measured for the 6th, +0.02u fitted for a 7th).
  At the most optimistic it is about +1u in the clean pool.
- What is left of any LM after the pool and the other LMs (0.1-2.3% of its variance) behaves like run noise.
- Scoring more column orders would not change this (B: < 10u on a single LM, less in the stack).

**Scope.** This bounds more of the same family: GPT-2 small or distilgpt2, compact or natural text, more seeds, more
orders. It cannot rule out a fundamentally closer replica of the generator. Nothing tried so far moved off the shared
LM subspace, though: three model sizes, two formats, ten runs (4 public, 6 own; the own ones with replica
pretraining). GPT-2 medium overfit (m42).

## Decisions

- No more LM training runs. n43 stays unfinished.
- Backlog #7 (target-first LM member) is done: the channel is saturated.
- 0104 / 0105 stay inconclusive, and the finals plan (0052 + 0099) is unchanged.
- No ledger records: these 79 refits are ablations of existing members, not new models. Every number is in the logs
  above and in `work/lm_coverage/stack_subsets.jsonl`.
