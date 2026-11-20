# Stacking strategies: is there a better way to combine the 0023 pool? (2026-11-18)

**Question (user).** Instead of one logistic regression over every member, does a better stacking strategy
(transform, regularisation, member selection, objective, meta-learner, levels) beat 0023 on nested CV? No
fixed improvement bar: small consistent gains count and may be submitted.

**Method.** `stack_strategies.py` refits 23 strategies on the exact 0023 member matrix. Each is nested like
`src/stack.py`: in outer fold k, every hyperparameter is chosen by inner CV over the four training folds, the
strategy is refitted on them and scores fold k. Two pools:

- **full:** 0023's 108 members.
- **nowide:** the same without goodpjw2008's two wide stacks, whose OOFs have leaky inputs. This is the clean test.

`strat_analyze.py` reports these quantities (1u = 1e-5 AUC):

- the fold-mean gain;
- a paired DeLong SE (per fold, combined);
- P(private gain) = Φ(d / √(se² + se_240k²));
- a **selection-aware** estimate: pick the best strategy on 4 folds and score it on the 5th.

`strat_widelm.py` splits each full-pool gain into the part a fixed mix (1−β)·base + β·wide_lm would give at the
same β, and the residual.

**Step 0: the solver** (`solver_check.py`). 0023 used sklearn `newton-cholesky`. On these collinear members it stops
about 1 objective unit short, and where it stops depends on the BLAS thread count: fold 0 is −2.48u with 6 threads
vs 12. Exact damped Newton is thread-independent and lands at +0.12u / +0.36u on folds 0 / 2. So every strategy here
is solved exactly and compared with `base` (the 0023 recipe solved exactly), whose result is −0.15u vs 0023 (3/5).
The unit tests match NewtonLR's optimum (max gradient 8e-8); the non-negative fits pass KKT at 1e-17; the test
pipeline reproduces 0023's test ranking at Spearman 0.9999983.

| Strategy | Full vs base | Up | Clean (nowide) vs base | Up | Note |
|---|---|---|---|---|---|
| best1 (single best member) | +14.6u | 5/5 | −91.6u | 0/5 | full = wide_lm alone (leaky OOF) |
| nonneg (weights ≥ 0) | +7.2u | 4/5 | **−29.7u** | 0/5 | full gain = wide_lm weight 1.6 |
| family_only (one weight per family) | +5.1u | 3/5 | −35.2u | 0/5 | wide-driven |
| anchor_widelm (wide_lm unpenalised) | +4.7u | 3/5 | n/a | | wide-driven |
| hill (Caruana, best prefix) | +4.5u | 4/5 | −31.7u | 0/5 | 80% wide_lm |
| hier (per-family stacks → level 3) | +3.2u | 2/5 | −21.3u | 2/5 | wide-driven |
| **cbag (average of the fits at all 5 C)** | **+1.4u** (+1.2u vs 0023, 4/5) | 2/5 | **+2.8u** | **4/5** | **adopted: 0052** |
| gauss_cbag | +1.3u | 3/5 | +2.0u | 3/5 | noisier than either part |
| shrink_family (L2 toward family weight) | +0.6u | 3/5 | +1.1u | 1/5 | |
| gauss (probit ranks) | +0.6u | 3/5 | +2.9u | 4/5 | residual +3.3u after the wide shift |
| resid_gbdt (LightGBM on the base margin) | +0.4u | 4/5 | +0.4u | 1/5 | early stopping keeps 1 tree |
| shrink_mean (L2 toward common weight) | 0.0u | | 0.0u | | identical to base |
| prune_dups (drop near-duplicates) | −1.0u | 1/5 | +2.3u | 3/5 | |
| raw (member's own scale) | −2.5u | 1/5 | −1.8u | 3/5 | |
| foldrank (rank within fold) | −2.7u | 2/5 | −0.1u | 3/5 | fold shifts are real (KS 104/108 > null) but not useful |
| balanced (class-weighted loss) | −3.2u | 2/5 | −6.2u | 2/5 | |
| two_views (logit-rank + rank) | −4.5u | 1/5 | −7.5u | 1/5 | overfits |
| pca (top-k components) | −8.2u | 0/5 | +0.3u | 2/5 | |
| rank (uniform) | −27u | 1/5 | −27u | 1/5 | tails carry the signal |
| ridge / mean_all / lda | −85 / −121 / −418u | 0/5 | −88 / −121 / −395u | 0/5 | |
| M1 (base+raw+gauss+two_views) | −0.1u | 3/5 | +1.2u | 4/5 | pre-registered average |
| M3 (all strategies) | +7.2u | 5/5 | +4.0u | 3/5 | wide-driven in full |

**What the numbers say.**

1. **No strategy beats the 0023 recipe once picking is accounted for.** In the clean pool, picking the
   best-looking strategy on 4 folds and scoring it on the 5th gives **−0.2u**.
2. **Every full-pool gain is "more weight on wide_lm".** How far a strategy moves toward wide_lm correlates
   +0.75 with its gain over 19 strategies. A fixed mix at the same β beats each fitted wide-weighting strategy
   by 4–9u (0–1 folds of 5). The fixed-mix curve rises to wide_lm alone (+14.6u) and peaks at β = 1.2. CV
   cannot tell how much of that is wide_lm's leaky OOF.
3. **Contrasts between members carry real signal.** Forbidding negative weights (−30u), keeping only the
   top components (−8u full), one weight per family (−35u), or stacking families separately (−21u) all
   lose in the clean pool.
4. **The C-bag is the only small gain that is consistent in both pools:** +1.2u vs 0023 (4/5, paired SE
   1.5u) and +2.8u in the clean pool (4/5). Its test file sits closer to 0023 than its OOF does (test/train
   ratio 0.31), so the private effect is likely smaller still.

**Public check** (resolution from `kgkit ledger compare --public-n 60000`):

- 0052 = 0.95297 vs 0023's 0.95303: −6u against a paired SE of 5.9u.
- 0099 (C-bag + wide_lm, the 0038 recipe) = 0.95308 vs 0038's 0.95309: −1u against SE 2.9u.

Both are noise, as fixed before the scores came back. wide_lm alone vs 0023 would need SE 16u, so the public
board cannot check the wide_lm question either. Corrections to the journal: the public paired SE for
0034 / 0038 vs 0023 is 8.3u / 8.1u, not 2.4u. 0034's −38u public is −4.6 SE (the wide stacks carry real
test signal); 0038's +6u is +0.7 SE.

**Decision.** Baseline 0052 (C-bag), kept under the no-threshold rule with its uncertainty stated. Finals
candidates: 0052 + 0099. The C-bag versions of 0023 + 0038 are within noise of them on every measure. Ledger:
0048–0099 (phase "Stacking strategies: 23 recipes on the 0023 pool").

Caches (`stack0023_cache.npz`, `stack0023_raw.npz`, `strat/*.npz`) live in `work/dm/` (ignored). Run the scripts
from the repo root; `stack_cache_raw.py` rebuilds the raw-scale cache.
