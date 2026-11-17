# TabPFN-3.5 near-full context (backlog #21) — DISCARD

**Question.** Does a TabPFN-3.5 member at near-full labelled context (recon #21, S6E9 2nd place: AUC
rose ~+18.6u per doubling of context, not saturating) add anything to stack 0023 that the public
members lack?

**Setup.** `tabpfn==9.0.0`, TabPFN-3.5 checkpoint, `n_estimators=2`, `ignore_pretraining_limits=True`,
`fit_mode='fit_with_cache'`, `memory_saving_mode=True`, `kv_cache_precision='int8'`. Inputs = the 43-col
matrix from `src/make_tabpfn_inputs.py` (19 raw+bool, 5 ordinal categorical, 18 leakage-free GPT-2 BPE
token features, 1 out-of-fold LM LLR column = `0016_lm-tf-s11`). Run on dangvudinh's (acc2) Kaggle T4 via
`kernels/tabpfn/run.py` (weights are Prior Labs license-gated → `TABPFN_TOKEN`, kept out of the repo).
Fold-0 screen: context = a subsample of folds 1-4 (all 9,352 positives + random negatives), predict the
139,992 fold-0 rows. Stack gain measured with `work/probe_fold0_member.py` (10 random-half repeats).

**Result.** The context lever does not fire on our data — TabPFN saturates by 200k context:

| Context | Standalone fold-0 AUC | Fold-0 stack gain (vs public 'all') | Spearman w/ lm_megayak | Fit time |
|---|---|---|---|---|
| 200,000 | 0.94767 | +0.000002 +/- 0.000005 (7/10) | 0.977 | 777 s |
| 320,000 | 0.94765 | -0.000008 +/- 0.000006 (5/10) | 0.979 | ~2600 s |

- 200k -> 320k standalone AUC is flat (0.94767 -> 0.94765): no "+18.6u/doubling" here. Our signal is
  mostly additive (EDA: logistic 0.9419 vs LGBM 0.9465), so TabPFN's in-context learning saturates early,
  unlike S6E9's richer data.
- The member is 0.98-correlated with the LM member already in the stack; its standalone AUC (~0.9477) sits
  below the stack's fold-0 ~0.952. Stack gain is zero-to-slightly-negative, far inside the 2e-4 ROPE.
- T4 memory ceiling: 559,968 and 428,000 contexts OOM even with int8 KV cache (our 43-col matrix; S6E9 fit
  428k because their precision/shape differed). 320,000 is the most a T4 holds here.

**Decision.** DISCARD #21. Near-full-context TabPFN-3.5 adds nothing on this data; not promoted to a 5-fold
run. Same story as every honest member family since 0007 (own LM, AO-ARM, masked MLP, GLM-boost, BPE): the
public stack already holds the generator-token signal. GPU spent: ~1.2 GPU-h on dangvudinh (2 fold-0 runs).

Files: `fold0_idx.npy`, `fold0_oof.npy` (320k run), `meta_320k.json`. Kernel + input builder stay in
`kernels/tabpfn/` and `src/make_tabpfn_inputs.py` for reuse.
