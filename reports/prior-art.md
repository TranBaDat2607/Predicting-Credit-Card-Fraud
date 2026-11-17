# Prior art for a saturated stack: techniques we have not tried (2026-11-17)

Scope: what moved AUC once a wide public-OOF logistic stack had saturated. This report extends
`reports/series_recon_2026-11-16.md` and does not repeat its member-family findings (LMs, AO-ARM, TabPFN, BPE keys,
RTD transformers). The question here is what to do around the stack: how to combine, pseudo-label, exploit the
generator, augment, and hedge the final picks.

Sources. Most write-ups are the kgkit dumps in `work/recon_series/` and `work/recon_disc/` (first posts plus replies,
fetched 2026-11-16, read again today). Kaggle pages are rendered with JavaScript, so WebFetch only returns the title. I
could not fetch any new Kaggle thread today; for example, S6E4 4th "more ensemblers than models" (696054) returned only
its title. I could not retrieve an S3E4 (synthetic credit-card fraud) write-up at all, so it is left out. External
sources are cited by URL. All numbers are the authors' own claims. 1u = 1e-5 AUC. Our reference is 0023: nested CV
0.95240, public 0.95303, ROPE 2e-4 (20u).

## 1. Competition table

| Competition | Year | Metric | What moved the score late (1–2 lines) | Link |
|---|---|---|---|---|
| PS S6E10 1st (Deotte) | 2026 | AUC | Target-first GPT-2, fine-tuned starting from a **replica trained on the original data**; then 245 public pairs in an LR stack. Says Playground data is "created using GReaT" | [754683](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754683) |
| PS S6E10 7th | 2026 | AUC | Fold-mean test predictions (not refits) **so that test inputs match what the stacker saw**; 10-fold-within-5 GBDTs got the largest coefficients after TabPFN; travel-type LGBM experts; slot B = 2-weight blend with a public stack | [754646](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754646) |
| PS S6E10 11th | 2026 | AUC | LR blender of 300+ members at **C=0.001**. Simulated "fake public" hill climbing lowered "fake private" within 3 rounds | [754666](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754666) |
| PS S6E10 29th | 2026 | AUC | Re-tuned C as the pool grew (C 0.1 → 0.01 at 364 members: +3u, more than any member). Measured the **generator sampling temperature T≈0.7**. Fixed-epoch NN OOFs. **Distillation null (+0.0005 of pure leak)** | [754691](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754691) |
| PS S6E10 (AO-ARM, private 0.96304) | 2026 | AUC | 189 own streams in one LR plus a "small signed-pooling correction"; XGB NCE variants; original-data teachers | [754814](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754814) |
| PS S6E9 2nd | 2026 | AUC | Level-3 blend over [TabPFN, stack A, stack B, GAR-LLR]; **AUC-direct level 3 +1.6u**; distilgpt2 fine-tuned on the original → LLR columns (+2.8u to the stack, 5/5); 85 label-free transductive group columns (+2.4u to the stack); placebo-column gate; finals chosen with a pair model | [744815](https://www.kaggle.com/competitions/playground-series-s6e9/discussion/744815) |
| PS S6E9 3rd | 2026 | AUC | **Soft pseudo-labels: all 286k test rows added to each fold's training, labels from a teacher that excluded that fold. Soft > none > hard; permuted soft labels much worse.** The 328-model stack frozen as one column, plus 59 "jointly fitted experts" at a looser C: +7.7u (exploratory, not nested) | [744848](https://www.kaggle.com/competitions/playground-series-s6e9/discussion/744848) |
| PS S6E9 13th | 2026 | AUC | Multi-split averaging, A(k) ≈ A∞ − 21u/k, "only part of it reaches the test set"; damped-Newton LR; final 2 = 70% own stack + 30% public blends (same private) | [744938](https://www.kaggle.com/competitions/playground-series-s6e9/discussion/744938) |
| PS S6E8 7th | 2026 | AUC | **C-bag** (6 LRs, C 0.01–3, rank-averaged); **negative residual correctors** (minus 25% of a public-only stack, minus 10% of a Rank-Gauss stack: +2.9u); 50 weak public models +6.0u vs +1.3u for a random control; won with a Gaussian-copula public hedge | [738650](https://www.kaggle.com/competitions/playground-series-s6e8/discussion/738650) |
| PS S6E8 14th | 2026 | AUC | LR on standardized **rank AND logit** of every column, with shrinkage toward the plain rank mean chosen in the inner folds; pruned 120 harmful public columns (nested) | [739004](https://www.kaggle.com/competitions/playground-series-s6e8/discussion/739004) |
| PS S6E3 1st | 2026 | AUC | 4-level stack: L1 feature extractors (kNN, DAE, TE), L2 and L3 GBDT/NN on nested OOF, L4 LR on L3+L2; OOF and test predictions used as pseudo-labels / KD into new single models (no numbers) | [686686](https://www.kaggle.com/competitions/playground-series-s6e3/discussion/686686), [NVIDIA blog](https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/) |
| PS S6E2 1st / 4th | 2026 | AUC | 1st: ridge on an Optuna-selected subset of OOFs; full-data refit with 20 seeds beat fold averaging. 4th: hard-label distillation student was **below** its teacher (0.95567 vs 0.95580); rank-average of 4 blends | [679376](https://www.kaggle.com/competitions/playground-series-s6e2/discussion/679376), [679414](https://www.kaggle.com/competitions/playground-series-s6e2/discussion/679414) |
| PS S5E10 5th (Deotte) | 2025 | RMSE | 100-fold TabM; XGB stacked over TabM OOFs; **PL test from the 7-model ensemble, retrain TabM, rebuild the ensemble** (CV and LB up, no number) | [614079](https://www.kaggle.com/competitions/playground-series-s5e10/discussion/614079) |
| PS S5E6 1st (Deotte) | 2025 | MAP@3 | NN level 2 + XGB level 2 averaged beat each alone; pseudo-label rows for the NN and pseudo-label columns (kNN) for XGB | [587393](https://www.kaggle.com/competitions/playground-series-s5e6/discussion/587393) |
| PS S5E11 1st | 2025 | AUC | Ridge and hill climbing best; **nonlinear stackers (LGBM/CB/NN) much worse** | [647362](https://www.kaggle.com/competitions/playground-series-s5e11/discussion/647362) |
| IEEE-CIS Fraud 1st | 2019 | AUC | UID = card1+addr1+(day−D1); UID aggregates (local AUC 0.9363 → 0.9472); **post-process: replace each prediction with its UID's mean** | [NVIDIA blog](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution) |
| PS S6E11 forum (757897) | 2026 | AUC | Simulated probing: +27u public / −10u private. **Stacks agree 21e-4 on train but differ by 78e-4 on test** (test files are smoother fold means or refits; 139 positive and 139 negative weights amplify the difference); averaging two independent stacks: CV unchanged, public 0.95306 | [757897](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/757897) |
| Netflix Prize 2nd (FWLS paper) | 2009 | RMSE | Blend weights are linear functions of meta-features (interaction terms member × meta-feature) | [arXiv 0911.0460](https://arxiv.org/abs/0911.0460) |
| AutoGluon-Tabular paper | 2020 | various | Multi-layer stacking with **skip connections** (raw features passed to the stacker layers) and repeated k-fold bagging | [arXiv 2003.06505](https://arxiv.org/abs/2003.06505) |

## 2. Techniques by area: what was done, the gain, the cost, and whether it transfers to a ~110-member stack

### (a) Stacking and ensembling beyond one logistic stack

1. **Frozen stack column plus near-miss members at level 3** (S6E9 3rd; S6E9 2nd level 3).
   - What they did: S6E9 3rd kept the 328-model stack as one fixed column and fitted new "experts" next to it at a
     looser C: +7.7u, not nested. S6E9 2nd's final was an LR over a few strong inputs (two stacks, TabPFN, GAR-LLR).
   - Why it might transfer: in a flat stack of 110 collinear columns, one added column shares the L2 penalty with
     everything else. Our near-miss own members, each inconclusive alone, have never been tested together on top of a
     frozen 0023: 0026 BPE GBDT +7.9u, 0018 AO-ARM +2.3u, 0016 LM, 0012 MLP, the classcond pseudo-likelihood variant.
   - Caveat: the 0023 OOF used as a level-3 input must be built inside each outer fold (double nesting). Otherwise its
     weights have seen the scored fold's labels.
   - Cost: under 1 h CPU (src/stack.py already supports nested fits).

2. **C-bag and multiple meta-learners averaged** (S6E8 7th: 6 LRs at C 0.01–3, rank-averaged; S5E6 1st: NN-L2 + XGB-L2
   averaged; S6E3 1st: L4 LR on L3 + L2).
   - Gain: in S6E8 the C-bag beat a single C. Removing even the weakest-C member cost 1.9u.
   - Transfer: our inner CV AUC is flat over C 0.008–0.07 (0028), so a C-bag will be near zero in CV. Its value is
     robustness: an average over C damps the large positive and negative weights.
   - Nonlinear meta-learners lost in S5E11 1st, S6E2 1st and S6E10 29th, and also in our own residual booster (−6u).
     Do not stack nonlinearly.

3. **Rank and logit views of each column, shrinkage toward the rank mean** (S6E8 14th).
   - What they did: two standardized inputs per member; the shrinkage factor was chosen in the inner folds (it ended
     at 1.0, so no rank-mean mixing in their final).
   - Transfer: we use logit-ranks only. A second view doubles the columns, so expect at most +1u. The shrinkage
     toward the rank mean is a hedge knob.

4. **Negative residual correctors / signed pooling** (S6E8 7th: minus 25% of a public-only stack and minus 10% of a
   Rank-Gauss stack, +2.9u; S6E10 AO-ARM team: "small signed-pooling correction").
   - Transfer: our stack already has unconstrained signs over 110 members. A correction stack is in effect a second
     level-3 input. Cover it inside item 1 by adding a public-only sub-stack and an LM-only sub-stack as level-3 inputs.

5. **Member pruning by nested sealed-fold delta** (S6E8 14th dropped 120 harmful shared columns, about +6u combined
   with adding 71 others; S6E2 1st used an Optuna subset search).
   - Transfer: the gain is small, and subset search on OOF overfits unless the search is nested. Low priority.
     Exception: members whose NNs or GBDTs early-stop on the scored fold. Their OOF is inflated about +0.0002 and the
     stacker overweights them (S6E10 29th). Dropping them is a robustness move (see (e)).

6. **Feature-weighted linear stacking / segment-gated stacks / skip connections** (Netflix FWLS; AutoGluon; S6E10 7th
   travel-type experts).
   - What to try: weights as functions of a few meta-features: merchant_category ∈ {Crypto, Gift Cards, Electronics},
     cvv_retry_count, auth_method. These are the segments with the lowest within-segment AUC in reports/eda.md §5.
     Keep the parameter count small by using family means (LM, GBDT, GLM, NN) × segment.
   - Prior: negative. Our residual booster from the stack logit was −6u, and no single feature or pair added more than
     +4u (studies/realmlp_value).

### (b) Pseudo-labelling and distillation

7. **Soft pseudo-labels with a fold-safe teacher** (S6E9 3rd; S5E10 5th; S5E6 1st).
   - What they did (S6E9 3rd): all test rows were added to each fold's training set, soft labels from a teacher that
     never saw that validation fold. Soft labels beat none and none beat hard; permuted soft labels were much worse.
     Their combo-TE LGBM also put soft pseudo-labels into the TE statistics (S6E9 2nd member list). S5E10 5th
     retrained TabM on the PL test set, then rebuilt the ensemble (CV and LB up).
   - Null results: S6E9 2nd found PL'd TabPFN context rows added nothing. S6E10 29th found distillation from OOF was
     +0.0005 of pure leak and null once honest. S6E2 4th's hard-label student was below its teacher.
   - Teacher constraint: the public banks' test files are fold means or refits that saw every training fold, so they
     cannot teach fold k. Teacher = our own members only (0026, 0008, 0012, LM s11, AO-ARM), with per-fold test
     predictions; their own stack is about 0.951.
   - Best use here: soft-PL'd value TE. account_balance has 43k values, about 16 train rows each; test adds about 7
     more. Also try a PL'd student GBDT trained with cross-entropy on [0,1] labels.
   - Transfer to the stack: weak. A student distilled from members the stack already holds brings little new
     information. Expected +0–5u, cost 3–4 h CPU.

8. **Distil the stack into a single model, then feed it back**. Deotte's KGMON playbook recommends it; no numbers.
   - Hard to make honest here: the public stack is the teacher, and it saw every fold.
   - Not recommended.

### (c) Exploiting the synthetic generator

9. **Temperature fingerprint, then a GReaT replica LLR** (S6E10 29th, S6E9 2nd, S6E10 1st).
   - Temperature check (S6E10 29th): fit a per-column T so that the original distribution sharpened by 1/T matches the
     synthetic marginal. Both high-cardinality columns gave T≈0.7, with KL 0.308 → 0.004 for departure delay. A T
     shared across columns is the signature of LM sampling.
   - Our EDA (reports/eda.md §4) fits that pattern. Every right-skewed marginal shrinks toward its mode: amount mean
     132 → 80, distance 22 → 14, balance 3317 → 2065, while the label rate is kept (1.70% vs 1.67%). This is
     consistent with GReaT conditioning on the target column first and sampling the rest at T<1.
   - Replica LLR: distilgpt2 (GReaT's default base) fine-tuned on the original 20k rows in the "col is value" format
     with random column order, then score log P_T(x|y=1) − log P_T(x|y=0) at the fitted T. In S6E9 2nd, 2 LLR columns
     gave +2.8u to the stack (5/5) and +4.7u as a single-model input. In S6E10 1st it served as the initialization
     ("replica") for the target-first LM.
   - Transfer: our synthetic-trained LMs (4 public + own) may already hold this. The replica is a different
     information source, though: it brings the original labels through the generator's own family, and our original
     lookups (~0) did not test that.
   - Cost: the T check takes 30 min CPU; the replica LLR takes about 3–5 GPU-h.

10. **Label-free transductive group statistics** (S6E9 2nd GAR columns; S6E9 13th latent group means).
    - Done: counts (+2u). Not done: leave-one-out means of the other columns within a value or token key.
    - Prior: low. studies/row_copy found no row fragments shared between rows, and S6E9 744910 reports "composition
      mix" features gave nothing on top of the token keys.

11. **IEEE-CIS UID averaging, near duplicates, ID shift** (IEEE-CIS 1st; S5E12 2nd). Not applicable here: the rows
    are i.i.d. synthetic with no entity key, no train–test overlap, AUC(id) = 0.4985, and row_copy found nothing.

### (d) Target-aware augmentation

12. Missingness-augmented members: S6E8 14th +4.7u, but those data had real missing values. Our masked MLP (0013) was
    null.
13. GReaT-style random column order is already inside the LMs.
14. Original rows appended helped in S6E10 29th only after the route features (+2–3e-4). Our original data has
    different marginals; it is low priority.

Nothing new and promising here.

### (e) Final-pick hedging for the private split

15. **Measure and damp the OOF-vs-test mismatch** (757897).
    - The issue: public test files are smoother than their OOFs, and a stack with many positive and negative weights
      amplifies the difference. The 1/k rule (S6E9 13th) points the same way: multi-split gains only partly reach
      test.
    - Diagnostic: compare 1 − corr(rank-logit) between 0023 and a variant on OOF and on test. Variants: a
      non-negative-weight fit, C=0.003, and the C-bag.
    - Decision: if test disagreement is several times the OOF disagreement, the second final should be the more
      regularized variant within ROPE, or the average of two independently built stacks (757897: CV unchanged,
      public 0.95306).
16. **Drop members whose OOF is inflated by early stopping on the scored fold** (S6E10 29th dropped every public NN in
    its second final). Audit which 0023 members do this from their notebooks.
17. **Never tilt toward the public LB.**
    - S6E9 2nd: Δprivate ≈ +16.7u − 0.88·Δpublic.
    - S6E10 11th: fake-public hill climbing hurt fake-private within 3 rounds.
    - 757897: +27u public, −10u private.
    - Paired public noise SD ≈ 109·√(1−ρ) u (S6E9 2nd), i.e. about 3.5u at ρ=0.999.
    - Counterexample: S6E8 7th won with a public-tilted Gaussian-copula hedge. One lucky case does not change the
      expected loss.
18. **Own-only safety stack.** S6E8 14th's own-only safety pick lost 4.6e-4 private to the pooled primary. Our
    own-only stack is far weaker (about 0.951), so this is not a useful hedge here.

## 3. Ranked recommendations (gain = expected nested CV on top of 0023)

| # | Technique | Gain | Prob | Cost | First experiment |
|---|---|---|---|---|---|
| 1 | Level-3 over a frozen, double-nested 0023 plus all near-miss own members (0026, 0018, 0016, 0012, classcond) plus family sub-stacks (public-only, LM-only) | +2–8u | 0.35 | 1 h CPU | `stack.py` level-3 mode: inputs = per-outer-fold-refit 0023 logit + 6–8 columns, C by inner CV; compare vs 0023 |
| 2 | Hedge diagnostics: C-bag, non-negative LR, C=0.003; OOF vs test dispersion; early-stop member audit | ~0 CV, protects private | 0.6 | 1–2 h | compute 1−ρ(0023, variant) on OOF and on test; pick the second final from it |
| 3 | Soft-PL test rows (fold-safe own teacher) in value TE plus a PL'd 0026 student | +0–5u | 0.2 | 3–4 h CPU | teacher = nested stack of own members with per-fold test preds; rerun 0026 with test rows weight 1, soft labels |
| 4 | Temperature fingerprint, then a GReaT replica LLR (distilgpt2 on the original) | +0–3u | 0.15 | 0.5 h CPU + 3–5 GPU-h | fit per-column T (KL) original → synthetic; continue only if a shared T is found |
| 5 | Weak / partial-view / kNN long-tail members at strong shrinkage | +0–3u | 0.2 | 2 h CPU | 4-leaf LGBM on {numerics only}, {flags + cats only}, {without the top 3}; kNN (k=200) on TE features; add as a group |
| 6 | 10-fold-within-5 versions of 0026 (split each frozen fold in two) | +0–3u (CV optimistic) | 0.2 | 2–3 h CPU | 0026 recipe with 10 inner splits mapped to our 5 folds |
| 7 | Rank + logit dual view / shrink toward rank mean | +0–1u | 0.2 | 0.5 h | `stack.py --transform rank+logit` |
| 8 | FWLS segment-gated weights (family × risky segment) | +0–2u | 0.1 | 2 h | 4 family means × 4 segment dummies as extra level-3 columns |

Avoid: hard pseudo-labels, distillation from OOF or from the public stack (leak), nonlinear meta-learners, public-LB
tilting, original rows appended, UID-style post-processing.

## 4. Pitfalls reported by winners

- Early stopping or epoch selection on the scored fold inflates OOF by about 2e-4, and the stacker gives those members
  the largest weights (S6E10 29th).
- Teachers that saw the validation fold inflate pseudo-label and distillation CV by about 5e-4 (S6E10 29th).
- Test files that are fold means or refits are smoother than OOF, so a stack fitted on OOF amplifies the test
  differences (757897; S6E10 7th kept fold means for that reason).
- Re-tune C whenever the pool grows (S6E10 29th: +3u).
- sklearn's default tol stops early on collinear logits (S6E9 13th: 0.35u). Our Newton solver already handles this.
- Placebo columns cost −3 to −8u per 24–58 columns (S6E9 2nd). A wide new feature block must beat that dilution.
- Public LB at about 60k rows cannot resolve gaps below about 3–5e-5.
