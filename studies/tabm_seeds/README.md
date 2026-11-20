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

0108, the public TabM inside 0109, is honest. pytabkit's TabM takes nothing from its validation labels, so 0108's
edge over our seeds is a good draw (gap check below).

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
- **Each of our seeds is about 99u weaker than 0108.** It is not the unseen category values themselves: only 0.13%
  of OOF rows have one, and the whole gap is on the other rows (`unseen_gap.py`). Nor is it calibration (pytabkit's
  `calibration_method` is None for TabM). The gap check below settles it: seed luck plus a re-draw, not leakage.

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

## Gap check: does 0108's edge come from its validation set?

`tranbadat/s6e11-tabm-gapcheck` (`--gapcheck`, 7.8 min on 2×T4) ran seed 42 on our folds twice: once with the scored
fold as pytabkit's validation set (as in 0108), once with 8192 training rows (as in 0111). Ledger 0115 / 0116 are
diagnostics; the script is `gapcheck_eval.py`.

| fold | scored fold as validation | training rows as validation | 0108 | scored − training (DeLong SE) |
|---|---|---|---|---|
| 0 | 0.94908 | 0.94825 | 0.94912 | +83u (29u) |
| 1 | 0.94981 | 0.94951 | 0.94980 | +30u (30u) |
| 2 | 0.95376 | 0.95386 | 0.95373 | −10u (25u) |
| 3 | 0.94916 | 0.94920 | 0.94920 | −4u (30u) |
| 4 | 0.94350 | 0.94199 | 0.94351 | +151u (42u) |
| pooled OOF | 0.948992 | 0.948498 | 0.948999 | fold mean +50u, fold sd 68u, 3/5 up |

- **Our pipeline reproduces 0108.** The scored-fold run matches it at an OOF rank correlation of 0.99991-0.99994 per
  fold (test 0.99998), with every fold within 4u. The environment (torch 2.11 here, 2.8 there) changes nothing.
- **Seed 42 is a good seed.** With training rows as validation it scores 0.94850, above all 8 seeds of 0111
  (0.94745-0.94846, sd 35u). That is half of the 99u.
- **The other half is a re-draw, not a leak.** `val_label_test.py` refits pytabkit's TabM with 0108's settings on
  CPU (6000 training rows, the same seed) and changes only the validation set:
  - with true, shuffled or flipped validation labels, or with training rows as the validation set, the predictions
    are bit-identical;
  - one validation row with a category the training rows lack changes every prediction (max 0.047, test rows
    too). pytabkit fits the category vocabulary on the training and validation rows, and a bigger vocabulary gives
    a different initialisation: in effect, a new seed.

  On the real data every fold's scored part has such categories, so the two seed-42 runs are related draws: rank
  correlation 0.988-0.994, against 0.984 for two different seeds. Their gap lies on the rows whose values are all
  seen in training (+50u; `unseen_gap.py --pair`). The whole model differs, as a re-draw would.
- **Verdict: 0108's OOF is honest.** It is a strong draw of the same recipe, and its test predictions come from
  the same fold models. 0109 needs no repair.

## The same test on 0109's RealMLPs

0106 and 0107 also had the scored fold as pytabkit's validation set. `val_label_test.py --model` refits each with its
own notebook's settings (megayak's `run_mlp.py`, yekenot's notebook):

| member | scored fold used as | refit test: only the validation set changes | verdict |
|---|---|---|---|
| 0108 TabM (yekenot) | validation, 1 epoch | true, shuffled or flipped labels, or training rows: bit-identical | ignores the labels |
| 0106 RealMLP (megayak) | validation, `stop_epoch=2` | the same: bit-identical (`stop_epoch` puts pytabkit in refit mode) | ignores the labels |
| 0107 RealMLP (yekenot) | validation, best of 3 epochs on `1-auc_ovr` | the kept epoch follows the labels: epoch 1 with true or shuffled labels on the toy set, epoch 3 with flipped labels or training rows. Runs that keep the last epoch equal `stop_epoch=3` bit for bit | its log shows `1-auc_ovr` falling every epoch in all 5 folds, so epoch 3 was kept = the fixed-epoch model |

- pytabkit scores the 16-member ensemble as a whole once per epoch and keeps one epoch for all members
  (`lightning_modules.py`, `on_validation_epoch_end`). The logged metric is therefore the one it selects on.
- In all three, a validation row with a category the training rows lack re-draws the init (run E): noise, not a
  leak.
- **Verdict:** each NN member of 0109 gives a fixed-epoch model's predictions. None of 0109's gain comes from the
  scored fold's labels. 0107's honesty rests on its log, since its epoch rule did read the labels; it chose what
  the fixed rule would.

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
- 0114: inconclusive. It is equivalent to 0109 and not needed, since the gap check cleared 0108.
- 0115 / 0116 (the gap check's runs): diagnostics, discarded.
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
python kernels/tabm_seeds/make_kernel.py --user <kaggle user> --slug s6e11-tabm-gapcheck --args=--gapcheck  # push --hours 0.6
python -I studies/tabm_seeds/gapcheck_eval.py --log                   # 0115, 0116
python -I studies/tabm_seeds/unseen_gap.py --pair
work/venv-ptk/bin/python -I studies/tabm_seeds/val_label_test.py [--model realmlp-megayak|realmlp-yekenot]  # any env with pytabkit 1.8.0
```

Logs: `work/logs/tabm_seeds_*.log`, `work/logs/tabm_gapcheck_*.log`, `work/logs/tabm_val_label_test.log`; probe rows in
`work/scout1120/member_probe.jsonl`.
