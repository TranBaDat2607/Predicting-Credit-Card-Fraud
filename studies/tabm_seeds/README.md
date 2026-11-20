# 8-seed TabM on our folds: does it add to 0109? (2026-11-20)

**Question (user).** Run an 8-seed TabM on our folds with a fixed epoch count, with no scored-fold selection or
leakage, and measure what it adds to 0109 with the same honest checks as the scout. Units: 1u = 1e-5 AUC.

**Why this candidate.** In the scout (`studies/public_members_scout`) the public TabM 0108 (one seed) had the largest
unique share of the three NN members (3.1% of its variance against the 0052 pool). Its unique part was only
0.4-correlated with the RealMLPs', and it added +0.9u on top of the two RealMLPs. Part of one seed's unique part is
seed noise; an average of 8 seeds keeps the signal and drops most of that noise.

## Design (fixed before any result)

- **Recipe = 0108's.** yekenot's pytabkit 1.8.0 TabM_D: k = 8, `n_epochs = 1`, the same 52 features and parameters.
  Seeds 0-7, for the model and for the target encoder's inner shuffle.
- **No scored-fold selection or leakage.**
  - The scored fold never enters `fit()`. pytabkit's TabM requires a validation set, so it gets 8192 rows of the
    training part, rows it also trains on. It evaluates the validation set once per epoch and restores the best
    epoch (`tabm_interface.py`, read in 1.8.0); with one epoch there is one candidate, so nothing is chosen.
  - Target encoding of the 2 crosses: sklearn `TargetEncoder`, cross-fitted inside the training part. The scored
    fold and test get the training part's fit.
  - pytabkit fits its category encoder on the training and validation rows together. In the public run (scored fold
    as validation) the OOF rows' unseen categories got codes of their own, while test rows' did not. Here both are
    unseen alike.
  - Label-free encodings (value codes, quantile bins) are fit on all train rows, as in the public recipe.
  - Folds: `StratifiedKFold(5, shuffle, 42)`, rebuilt in the kernel and checked against the sha256 of
    `data/folds.csv`'s fold column before anything trains.
- **The member: the mean of logit(p) over the 8 seeds.** The variants (1, 2 and 4 seeds; the 8 seeds plus 0108) serve
  only as the seed curve.
- **Evaluation = the scout's** (`member_probe.py`):
  - The base is the exact 0109 refit (checked against `artifacts/0109`). The member is added with the 0052 C-bag
    recipe, warm-started at weight 0, and scored with paired DeLong per fold.
  - Then: the same without goodpjw2008's wide stacks; the stack's outer CV on SKF seed 7; the config chosen on the
    other folds (`select_lofo.py`); and the unique share and gradient z against the 0109 pool.

Run: `kernels/tabm_seeds` (`make_kernel.py` → `tranbadat/s6e11-tabm-8seeds`, 2×T4, 1.4 h cap).

## Answer: nothing to add

The 8-seed TabM adds **+0.2u** to 0109, inside the paired noise on all three checks. The TabM signal 0109 can use is
already in 0108 and the two RealMLPs, so the PyTabKit NN family is closed (the RealMLPs were already saturated, see
`studies/public_members_scout`).

## The run

`tranbadat/s6e11-tabm-8seeds` v1: 2×T4, 27.6 min, **0.49 GPU-hours**, 40 fits of 75-81 s. The fold check passed.
Environment: torch 2.11 (CUDA 13), sklearn 1.6.1, pandas 2.3.3, Python 3.13 (the public run: torch 2.8, Python 3.12).

| member (mean of logits) | OOF AUC | rank corr with 0108, OOF / test |
|---|---|---|
| single seeds 0-7 | 0.94745-0.94846 (mean 0.94801) | 0.977 (seed 0) / 0.9955 |
| 2 seeds | 0.94873 | 0.987 / 0.9959 |
| 4 seeds | 0.94896 | 0.991 / 0.9965 |
| **8 seeds = 0111** | **0.94906** | 0.990 / 0.9969 |
| 8 seeds + 0108 | 0.94917 | 0.992 / 0.9976 |
| 0108 (public, seed 42) | 0.94900 | |

- **Seed noise is large out of fold.** Seeds rank-correlate 0.977 with each other on OOF (min 0.963), while seed 0's
  test prediction, a mean of 5 fold models, correlates 0.9955 with 0108's.
- **Fold signature:** 0111's F is 194 on our folds and 0.45 on SKF seed 7, so it was built on our folds.
- **Each of our seeds is about 99u weaker than 0108.** Something other than leakage causes it:
  - not the category vocabulary: only 0.13% of OOF rows have a value unseen in their training part, and the whole
    gap sits on the other rows (`work/tabm_gap/unseen_gap.py`);
  - no calibration step: pytabkit's `calibration_method` is None for TabM;
  - with one epoch, no path in pytabkit's code takes the validation labels into the model.
  The environment and 0108's own seed are the candidates left. The paired run `tranbadat/s6e11-tabm-gapcheck`
  (`--gapcheck`: seed 42, 5 folds, the scored fold vs training rows as validation) was pushed on the main account;
  its outputs are private to that account, so collecting them waits until it is the active one.

## Stack probe (`member_probe.py`, base = the exact 0109 refit, 0.0000u)

| added to 0109 | gain | folds up | per fold |
|---|---|---|---|
| **8 seeds (0111, fixed before the run)** | **+0.22 ± 0.73u** | 3/5 | −0.2 +1.9 +0.5 −2.0 +0.9 |
| 8 seeds, without the wide stacks | +0.19 ± 0.73u | 3/5 | −0.4 +2.1 +0.7 −2.2 +0.8 |
| 8 seeds, stack outer CV on SKF seed 7 | −0.06 ± 0.83u | 2/5 | −0.4 −3.1 +2.6 +2.0 −1.3 |
| 4 seeds | +0.40 ± 0.85u | 3/5 | −0.7 +2.5 +0.9 −2.0 +1.3 |
| 2 seeds | +0.80 ± 0.70u | 4/5 | +1.4 +1.5 +0.9 −0.7 +0.9 |
| 8 seeds + 0108 | +0.22 ± 0.68u | 3/5 | −0.2 +1.9 +0.4 −1.8 +0.9 |
| one seed: 0 / 1 / 2 / 3 / 4 / 5 / 6 / 7 | +1.04 / +0.01 / −0.94 / +0.16 / −0.03 / −0.33 / −0.63 / −0.28u | | |

- **Unique share against the 0109 pool:** 8 seeds 1.0% (gradient z +2.5), one seed 2.3% (+1.6), 4 seeds 1.1% (+2.6).
  0108 had 3.1% against the smaller 0052 pool. The 8-seed mean has some unique signal 0109's errors point along, but
  too little for the refit to use.
- **Seed 0 is the top of 8 draws, not a better member.** Alone it gives +1.04u on 5/5 folds. The config chosen on the
  other folds among the 13 probed on 0109 is seed 0 every time (+1.04u, 5/5; `select_lofo.py --base-add ...`).
  - The 8 single seeds average −0.13u with a spread of 0.59u, the size of each probe's paired SE. Nothing says the
    seeds differ.
  - Seed 0's gradient z (+1.6) is lower than the 8-seed mean's (+2.5).
  - Logged as stack 0113 (= 0109 + seed 0): +1.04u vs 0109, 5/5, fold-spread t 5.8; with kgkit's seed-noise term
    P(better) 0.60. Public resolution for the pair is 4.3u (n = 60k). Inconclusive, not a final.
  - Fold-level checks cannot see seed luck. A seed's 5 fold models share its random state and 3/4 of their training
    rows, so its quirks repeat in every fold: 0113's fold-spread SE is 0.18u against a seed-to-seed spread of
    0.59u. The config chosen on the other folds inherits the same luck.

## Swap: our clean TabM in place of 0108

Does 0109's TabM gain depend on 0108 having had the scored fold as its validation set? The probe on the base 0052 +
0106 + 0107 (the two RealMLPs) adds each TabM in turn:

| third NN member | gain | folds up | per fold | gradient z |
|---|---|---|---|---|
| 0108 (public, seed 42) | +0.93 ± 1.03u | 4/5 | +3.5 +2.1 −2.5 +0.9 +0.6 | +2.2 |
| **0111 (own 8 seeds)** | **+1.21 ± 1.23u** | 3/5 | +2.2 +4.2 −0.9 −1.2 +1.8 | +3.4 |
| 0111 + 0108 | +1.24 ± 1.22u | 3/5 | +2.5 +4.1 −1.2 −0.9 +1.6 | +3.3 |

- The unique parts of 0108 and 0111 correlate 0.69. The two members carry the same channel, and the stack takes it from
  either.
- **0114 = 0109 with 0111 in place of 0108:** CV 0.952512, +0.28u vs 0109, 3/5 folds, paired SE 0.84u (t 0.3). Its test
  predictions rank-correlate 0.99998 with 0109's. The two are equivalent, so 0109's TabM gain does not hinge on 0108's
  validation set.

## Decisions

- 0111 (8 seeds): discard as an addition.
- 0112 (seed 0) and 0113 (0109 + seed 0): inconclusive.
- 0114: inconclusive. It replaces 0109 (and 0110's base) if the gap check shows 0108's OOF optimistic.
- Backlog #32 done.
- Finals unchanged: **0109 + 0110** (fallback 0052 + 0099).
- Both NN recipes are saturated in 0109; no more GPU runs of this family.

## Rerun

```sh
python kernels/tabm_seeds/make_kernel.py --user <kaggle user>          # then: kgkit gpu push ... --hours 1.4
python studies/tabm_seeds/build_member.py --log                       # 0111; --log --member tabm1 for 0112
D=data/ext/kout-s6e11-tabm-8seeds/members
B="mega_realmlp=artifacts/0106_pub-megayak-realmlp8/oof.npy yek_realmlp_ptk=artifacts/0107_pub-yekenot-realmlp-ptk/oof.npy yek_tabm_ptk=artifacts/0108_pub-yekenot-tabm-ptk/oof.npy"
python studies/public_members_scout/member_probe.py $B tabm8=$D/tabm8_oof.npy tabm1=$D/tabm1_oof.npy \
  --base-add mega_realmlp,yek_realmlp_ptk,yek_tabm_ptk --ref 0109_stack-0052-nn3 --grad   # + --drop ..., --outer-seed7
python studies/public_members_scout/select_lofo.py --base-add mega_realmlp,yek_realmlp_ptk,yek_tabm_ptk
python studies/lm_generator/stack_plus.py --name stack_0109_tabmseed0 --add 0106_pub-megayak-realmlp8 \
  --add 0107_pub-yekenot-realmlp-ptk --add 0108_pub-yekenot-tabm-ptk --add 0112_tabm1-own --parent 0109_stack-0052-nn3
python studies/public_members_scout/member_probe.py mega_realmlp=... yek_realmlp_ptk=... yek_tabm_ptk=... \
  tabm8=$D/tabm8_oof.npy tabm9=$D/tabm9_oof.npy --base-add mega_realmlp,yek_realmlp_ptk --grad   # the swap probe
python studies/lm_generator/stack_plus.py --name stack_0052_nn3_clean --add 0106_pub-megayak-realmlp8 \
  --add 0107_pub-yekenot-realmlp-ptk --add 0111_tabm8-own --parent 0109_stack-0052-nn3            # 0114
```

Logs: `work/logs/tabm_seeds_*.log`; probe rows in `work/scout1120/member_probe.jsonl`.
