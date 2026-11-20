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
