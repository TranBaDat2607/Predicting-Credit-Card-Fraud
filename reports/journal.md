# Journal — playground-series-s6e11

Dated narrative of the work, moved out of CLAUDE.md on 2026-11-18 (kaggle-grandmaster 1.25.1). Newest entries at the
bottom. Results live in the ledger (`kgkit ledger`), ideas in the backlog, analyses in `studies/*/README.md`; this file
is the story that connects them. CLAUDE.md keeps only a short `## Current state`.

### 2026-11-14 — bootstrap (unattended /kg-start run; nothing submitted)

Facts and assumptions (decided from recon + data, person not available to confirm):
- Metric **ROC AUC** on `is_fraud` probability. Assumed from 6+ public S6E11 repos plus the probability-valued
  sample submission (the official evaluation page is JS-rendered and wasn't read). `src/metric.py` is rank-based AUC.
- Deadline 2026-11-30 23:59 UTC (confirmed via `kaggle competitions list`). Daily limit 5 / 2 finals = Playground
  default, **assumed**. Public LB assumed to be ~20% of test (60k rows).
- External data (original dataset uditjain13/credit-card-fraud-detection-2026, ~20k rows) is assumed allowed
  (Playground norm) but `external_data_allowed` stays "unknown"; recon says it gives at most ~+0.00015.
- Data: 699,960 train / 299,984 test, 24 features (13 numeric, 5 categorical str, 6 bool), positive rate 1.67%,
  no missing values, no duplicate rows, no train/test overlap. Adversarial AUC 0.4985: **no shift**.
- CV: **StratifiedKFold(5, shuffle, seed 42)** on is_fraud -> data/folds.csv (frozen). Random i.i.d. split matches
  how Playground test sets are drawn. Fold std ~0.003, so compare models via paired per-fold deltas; ROPE 0.0002.
- Signal is mostly additive: plain logistic regression 0.9419 vs LightGBM 0.9465. Top features: cvv_retry_count,
  merchant_risk_score, velocity_score, auth_method, is_new_merchant.

Baselines (same folds): 0001 lgbm_baseline 0.94646, 0002 linear 0.94187, **0003 lgbm_leaves4 0.94770
(accepted baseline**, +0.00121 vs 0001, 5/5 folds, t=22), mlp_baseline (see ledger).
Environment note: foreground Bash runs longer than ~6 min got SIGTERM (exit 143); run long training with
run_in_background. Don't run two CPU-heavy jobs at once (12 threads): the shallow LGBM took 2x longer next to the MLP.
Ledger gotcha: `ledger decide <id> keep` also makes <id> the accepted baseline; re-set it with `decide <id> baseline`.
Public SOTA per recon: ~0.9528 OOF / 0.953 LB from shallow GBDT + in-fold digit/value TE + diverse blend.

Next: backlog top items — shallow LGBM (4-8 leaves), in-fold exact-value/digit target encoding, XGB/Cat members,
spline-logistic member, then hill-climb blend.

### 2026-11-14 — deep EDA (reports/eda.md "Deep EDA", studies/eda_deep/)
- No leak / no drift confirmed (adv AUC 0.4985, AUC(id) 0.4985). Original data downloaded to data/original/.
- Signal ~additive: depth-1 GAM within 0.0003-0.0006 of 4 leaves. Interactions/pairwise TE are low priority.
- Value-level TE is the lever: 2-fold nested screen +0.00126 digit-prefix TE, +0.00205 all value features vs raw.
  Original-data lookups ~0 (marginals differ a lot from synthetic). Counts +0.0002.
- Next: backlog #1 full 5-fold run (parent 0003), then GAM / class-conditional density / target-first LM members.

### 2026-11-14 — public work review (reports/public_work_2026-11-14.md)
- LB (1,785 teams): #1 0.95784, #2 0.95604, #3 0.95568, then a copy band at 0.9539 (47 teams at exactly 0.95388).
  Public top notebooks are inference-only "ladders" on Strike 9/10 files with no OOF; nested-CV replays confirm little.
- Honest numbers: self-trained ladder 0.9511 CV (LR→4 leaves→per-value TE→digit keys→seed-bag TE→GLM-boost);
  logistic stack of 278 public OOF models 0.95261 nested / 0.95306 public. Our 0001-0003 reproduce that ladder's first
  steps exactly -> our folds very likely equal the public banks' folds (verify the fold column before pooling).
- Combiners: plain logistic stack on logit-ranks wins; hill climb / nonlinear meta lose 2-5e-4 nested.
- 2026-11-14 exp 0004 (value TE, `--te exact,digit`): CV 0.94965 (+0.00196 vs 0003, 5/5 folds, t=4.6) KEEP -> baseline.
  Train AUC 0.95577 (gap 0.006). Public LB 0.95052 (first submission; LB ~ CV + 0.0009). Next: #14 inner early stop + #13 TE seed-bag, then #12 GLM-boost.
- 2026-11-14 GPU check (0005): same experiment on Kaggle 2xT4, LightGBM device=gpu: CV 0.94957, 183 s training vs
  133 s on the local 12-core CPU, plus session start-up. Keep shallow LGBM on local CPU; spend GPU quota on NN/LM members.
- 2026-11-14 stacking phase: public OOF banks use OUR folds (checked row for row). src/stack.py = nested logistic
  stack on logit ranks (C by inner CV). 0006 (42 members) 0.95203; 0007 (99 members incl. goodpjw2008's nested wide
  stacks) 0.95233 nested -> LB 0.95292 (~rank 299). goodpjw2008's wide LM stack alone is 0.95257: public members are
  saturated; only new information (more target-first LM seeds) can move us. LM on Kaggle T4: kernels/lm_tf/ (vendored
  megayak CC0 lm_member.py, patched fp16), ~6.8 h/fold/T4; seed 11 folds 0-3 running (sessions lm-tf-s11-a/b), fold 4 next.
  Queued GPU kernel -> delete + re-push at once (user preference).
- 2026-11-14 0008 GLM-boost (`--te exact,digit --glm-init`): 0.95026 (+0.00061 vs 0004, 5/5) = best own single model,
  but adds +0.000007 to the public stack (0009 discarded): the banks already have GLM-boost. KNOWN BUG (#112):
  `ledger baseline` returns the last 'keep' in ledger order (0008), not 0007; always pass the baseline id to compare.
- 2026-11-15 own target-first LM seed 11 (kernels/lm_tf, sessions a/b/c, src/assemble_lm.py): folds 0-3 0.94622 /
  0.94907 / 0.95518 / 0.94888, the weakest of the 5 LMs (megayak's same code is ~0.001-0.002 better; fp16 on T4?).
  Cross-fit stack on folds 0-3, 'all' set +/- this LM: -0.00001..-0.00002 (work/probe_lm_partial.py). More LM seeds
  of this recipe will not move the stack. Fold 4 (session c, + seed-12 fold 0 on gpu1) finishing ~07:00 UTC only to
  log the member. Plugin issue #114: gpu collect charges hand-written kernels ~0 GPU-hours (A ran 7.67 h).
- 2026-11-15 masking (user idea; studies/masking/): sentinel/clip/repeat flags, copied-from-original flags, and
  label-free masked-feature reconstruction residuals (src/mask_recon.py, `train_gbdt.py --mask-recon`). 0010 =
  0008 + recon: +3e-05 (t=0.27) discard; 0011 = 0007 stack + 0010: +1e-05 (t=1.0) discard, not submitted. Value TE
  and the LMs already hold what reconstruction measures. Untested: input masking as NN/LM training augmentation.
- 2026-11-15 phase "MLP member with input-masking augmentation": src/train_mlp.py (torch CPU, 3x256, quantile
  numerics + nested value TE + one-hot, 12 fixed epochs, ~3.5 min/fold locally; GPU not worth it at this size).
  0012 control 0.94904 (> every public RealMLP); 0013 recon masking p=0.15 (hidden cell -> x-hat, its TE zeroed,
  indicator) 0.94902, t=0.27, Spearman 0.996 with 0012: discard. Stack +0012 / +0013: -3e-06 / -5e-06 (0014/0015
  discard). Ledger: the 'keep' on 0012 made it the accepted baseline; the competition reference stays 0007.
- 2026-11-15 LM seed 11 complete (fold 4 0.94623): 0016 pooled 0.94910 (discard); stack 0007 + 0016 = 0017,
  -2.2e-05, 0/5 folds (discard, not submitted). Session c cost 6.68 GPU-h; seed-12 fold 0 (0.94697) sits unused in
  data/ext/kout-lm-tf-s11-c (needs 4 more folds, ~3 sessions; not worth it given 0017).
- 2026-11-15 studies/row_copy: original-row fragments are not copied (pair co-occurrence = chance, ratio
  0.97-1.05). With this, every honest lever tried lands within +/-3e-05 of 0007 (own LM, masking features,
  masked MLP, GLM-boost, row copies). Top 3 (0.95568) is +0.0028 above our honest LB 0.95292: not reachable
  without fitting the public LB.
- 2026-11-15 generative direction (user: "search the internet, do EDA, figure it out"). S6E10 write-ups: winners =
  generative P(x|y) models (target-first GPT-2; 4th AO-ARM from scratch + pretraining on all rows incl. test; 7th
  bagged long-trained generative transformer). studies/generative_eda (figures reports/figures/gen_*.png): class-
  specific couplings (velocity x txn_count / hours, amount x merchant_risk). studies/classcond: GBDT pseudo-
  likelihood +0.00011 on 0008 (5/5) but -0.00002 on the stack: the LMs hold it. Next: from-scratch any-order
  generative transformer, label-free pretraining on train+test, bagged seeds (no public member does this).
- 2026-11-15 AO-ARM (src/train_aoarm.py: from-scratch any-order transformer, digit tokens, label-free pretraining
  on train+test, Bayes over K orders). Kaggle T4 1.6 min/epoch (d256 L6). Screen 1, fold 0, 16 epochs:
  pretrained 0.94658, none 0.94630 (public LMs 0.9475-0.9492). Fold-0 stack check (work/probe_fold0_member.py):
  -8e-06 / +6e-06, Spearman 0.96 with megayak's LM. Screen 2 (d384 x 24 ep, d256 x 40 ep, 1.70 GPU-h): NOT
  undertrained, it overfits. The validation curve peaks at ep 8-12 (~0.9465) and falls (final 0.94164 / 0.94320) while
  the train loss keeps dropping. The overfit d384 is less correlated with the LMs (Spearman 0.93): fold-0 stack
  +4e-05 (10/10 splits, split noise only), 1/5 of the ROPE. Not promoted (studies/aoarm/). AO-ARM family closed.
- 2026-11-15 phase "Generative AO-ARM member": the main account's expiring 3.4 GPU-h ran folds 1-4 of the d384 recipe.
  0018 aoarm-d384-e24 5-fold CV 0.94407 (discard as a single model). 0019 = 0007 + 0018: nested 0.95235, +2.3e-05,
  4/5 folds, t=0.67, P(equivalent at ROPE)=1.00 -> discard, not submitted. The fold-0 screen (+4e-05) shrank by half.
  Every generative member (own LM, AO-ARM pre/nopre/d256/d384) lands within ROPE of 0007.

- 2026-11-16 re-recon with the Kaggle CLI (reports/recon.md, reports/pages/): **10 submissions/day** (not 5), 2 finals,
  teams of 3, merger deadline = 2026-11-30, external data allowed. LB 1,927 teams; we are 337th (0.95292). The 0.9542
  public tier = probe ladders steered by a regression model of the public board (authors expect them to lose on private).
  Unpooled different-family OOF banks: alexchilton/s6e11-oof-predictions (RealMLP, TabM, spline GLM), amanatar
  rank1-q17 bundle (16 models), davutkursun's RealMLP. Hedge idea for finals: average two independently built stacks (757897).
- 2026-11-16 pooled new banks (phase "Pool new public banks"; src/stack.py `--add alex q17 --drop ...`). 0020 +alexchilton
  (37 members): -5e-06, discard (its GBDT/TabM early-stop on the scored fold). 0021 +amanatar q17 (10 streams, anchor +
  6 duplicates left out): +1.07e-04, 5/5, but +3.6e-05 of it is q17_sameer_glm10f, built on StratifiedKFold(10) = not our
  folds -> inconclusive. **0023 = 0021 without it: 0.95240 nested, +6.4e-05 vs 0007 (4/5, z=2.15), KEEP = new reference
  stack** (public LB 0.95303 vs 0007 0.95292). 0022 (both banks): discard. Always check a public member's split before pooling, not only the
  bundle's fold column.
- 2026-11-16 studies/realmlp_value (user: "EDA before training RealMLP"): no room for a new RealMLP. 0025 = 0023 without all
  11 RealMLP members: +1.2e-05 (family carries no unique weight); residual booster on raw features from the stack logit
  -6e-06 (1-6 trees); no single feature or pair (incl. generative couplings) > +4e-06; NN unique parts no better than
  GBDT/GLM ones. Backlog #18 dropped. The raw features hold nothing the stack misses: further gains need either a new
  information source or final-pick robustness (#19), not another member family trained on the same features.
- 2026-11-16 series recon (reports/series_recon_2026-11-16.md, backlog #20-#25): S6E8-S6E10 winners = members the banks
  lack (target-first LMs, AO-ARM, full-context TabPFN-3.5, RTD-pretrained column transformers, GPT-2 BPE token keys).
  #20 done: `--te exact,digit,bpe` (tiktoken GPT-2 tokens of the raw CSV strings; below 1000 BPE == our int/decimal
  split, so new keys = first tokens of amount/balance + last-token (decimal-suffix) keys). 0026 = 0008 + bpe: 0.95081,
  +0.00054, 5/5, t=7.7 (best own single model). Stack 0027 = 0023 + 0026: +7.9e-06, t=0.95, inconclusive, not submitted:
  the LMs/bank already hold it. Submitted on user request: public 0.95300 (0023: 0.95303; gap within the
  ~3e-05 paired noise). Reference stack stays 0023 (`ledger baseline` prints 0026 because of bug #112).
  Kaggle accounts: competition data stays on accounts that joined; this CPU work runs locally.
- 2026-11-16 #24 stacker hygiene (src/stack.py `--solver newton`, `--cs`, `--auc-refine`): the exact damped-Newton
  LR gives fold 0 identical to sklearn's (the lbfgs fallback warnings are harmless); finer C grid 0028 -1e-06
  (inner AUC flat 0.008-0.07) discard; AUC-direct pairwise refinement 0029 -2.5e-05, 1/5 folds (inner +2..6e-06
  did not transfer) discard. The combiner is at its optimum: only new members can move 0023.
- 2026-11-16 #21 TabPFN-3.5 near-full context (studies/tabpfn_context; recon #21 / S6E9 2nd): ran on
  GPU account B T4, weights Prior Labs license-gated (TABPFN_TOKEN, kept out of repo). Inputs =
  src/make_tabpfn_inputs.py 43-col matrix (raw+bool, ordinal cats, 18 leakage-free GPT-2 BPE token feats,
  1 OOF LM LLR). Fold-0 screen: 200k ctx AUC 0.94767 (stack +2e-6), 320k ctx 0.94765 (stack -8e-6),
  spearman 0.98 w/ lm_megayak. SATURATES by 200k -> S6E9's +18.6u/doubling does not fire on our additive
  signal. T4 OOMs at 428k/560k even with kv_cache_precision=int8 (43 cols). DISCARD, not promoted to 5
  folds. Kernel kernels/tabpfn/, ~1.2 GPU-h spent. The public stack still holds everything an honest new
  member brings; 0023 stays the reference (public 0.95303).
- 2026-11-17 #22 RTD-pretrained column-token transformer (studies/rtd_transformer; S6E10 "Q-FT v2"): src/make_tokens.py
  (24 column tokens, vocab 44,728), src/train_rtd.py (d256 L6, MLM + 5x RTD on train+test, 3 h/T4 = 56 ep, fixed-epoch
  fine-tune), kernels/rtd/make_kernel.py (one seed per T4, `--init-from` resumes saved encoders), src/assemble_rtd.py.
  Ran on GPU account D (private datasets s6e11-rtd-tokens / s6e11-rtd-enc-a, no competition join). 4-ep fine-tune
  0030 CV 0.94444 -> stack 0031 -1.5e-05; 2-ep fine-tune 0032 0.94703 -> stack 0033 -9.7e-06 (both P(equiv)=1.00).
  Spearman with 0023 0.93-0.95: diverse when weak, redundant when strong. DISCARD, ~7.3 GPU-h. 0023 stays the reference.
- 2026-11-17 delta recon (reports/recon_delta_2026-11-17.md, reports/prior-art.md): nothing new beats noise. #26 stack input
  audit: goodpjw2008's two wide stacks (members of 0023, weights ~+0.44 each) are built on inputs we excluded as leaky:
  36 alexchilton members (scored-fold early stopping), sameershaikh27 gb10/fold10 (10-fold split), masayakawamata and
  wguesdon stack-level OOFs. wide_lm alone scores 0.95257 OOF (+1.4e-4 vs 0023, 5/5) yet public files built on it score
  0.95298-0.95316, no better than 0023's 0.95303. 0034 = 0023 without them: 0.95233 (-6.1e-05, 1/5, t=-2.1) =
  inconclusive. Public 0034 = 0.95265 (-3.8e-05 vs 0023, paired public SE ~2.4e-05): the wide stacks carry mostly real
  signal on test, not just leak. 0023 stays pick 1. Submit gotcha: this machine's IPv6 route to www.googleapis.com is
  broken, so `kaggle competitions submit` hangs at 0%; submit with urllib3 forced to IPv4 (allowed_gai_family -> AF_INET).
- 2026-11-17 #27 level 3 (src/stack.py `--l3 <ids>`: level-2 inner OOF per outer fold, refit at the outer C, then an L3
  logistic): 0035 = 0023 + own 0026/0018/0016/0012/0032 -> 0.95239 vs 0.95240 (L2 reproduces 0023 exactly; L3 C=0.01,
  weights level2 +0.84, AO-ARM +0.21, BPE +0.15). Discard: our near-miss members add nothing even jointly.
- 2026-11-17 #19 finals hedge (work/hedge_eval.py, src/avg_blend.py): 50/50 logit-rank averages with 0023, nested OOF:
  0034 -2.2e-05, 0007 -1.9e-05, 0035 +2.3e-06, 0037 (C=0.003) -1e-06, 0036 (independent, no goodpjw2008 inputs: alone
  0.95198) -1.05e-04, wide_lm +1.0e-04 / wide_stack +0.9e-04 (both optimistic: leaky inputs). Test-vs-train disagreement
  with 0023 (1-rho ratio): wide_lm 3.4, 0034 3.7, 0007 1.1, 0035 0.6. Hedge study studies/finals_hedge. Candidate 0038 = 0023 + wide_lm, CV 0.95251.
  Public 0038 = 0.95309 (+6e-05 vs 0023's 0.95303, ~2.5 public SE): best public so far. Planned finals: 0023 + 0038.

### 2026-11-18 — deep mining for a new signal (reports/deep_mining.md, studies/deep_mining/)
- Goal: a genuinely new source worth >= +2e-4 nested over 0023, or a documented negative. Fast exact harness: the cached
  0023 member matrix, refit with candidate columns (16 s, reproduces 0023 bit-for-bit).
- All negative, all within +-5u (ledger 0039-0044, all discard). Row order: shuffled (no autocorrelation, batch
  structure or id periodicity). Near-duplicates: none (0 rows equal on 23/24 cols). Class-specific memorization of
  original rows +1.1u. Forensic row aggregates -4.2u. OOF kNN labels -1.9u. Hard segment No Auth x CVV 0/1: gated
  stack -1.5u, in-segment residual booster 1-13 trees / 0u (within-cell AUC 0.91-0.93 everywhere: the segment is not
  special). Original-only models +0.1u. Class-conditional Chow-Liu BN +0.0u (cheap alternative-generator probe failed,
  so no GPU was requested).
- Generator fingerprint: every categorical/bool/low-card marginal = original^(1/T) with T 0.68-0.73 (KL -> 0), and the
  label marginal is untempered. GReaT-style target-first sampling at T = 0.7: the Bayes scorer is the tempered
  class-conditional LLR, which the public target-first LMs already estimate. This explains why every other family
  saturates.
- LB gap: fixing the 10 lowest-ranked public positives = +655u (#1 is +657u over us). A naive group-testing prober gets
  +170-230u public / 0u private in 161 probes. The 0.9543-0.9545 band = copies of two public notebooks that say they
  steer on a model of the public board. Probing explains #1/#3 in size; #2 (+534u in 64 subs) is unexplained but
  unpublished.
- validation-auditor: harness CLEAN (C=0.03 does not shrink new columns, quadratic level 3 null, enough power, no leak).
  Finals unchanged: 0023 + 0038. No submissions today. `decide 0023 baseline` restored the reference, so `ledger
  baseline` now prints 0023.
- 2026-11-18 follow-up (user: "stack all the partly informative parts anyway, private ranks on full precision?").
  Pre-set joint combos, nested: 18 screen columns -4.9u (fake-private 240k subsets: -4.0u, P(gain>0) 0.24), 7 own
  near-miss members -0.2u (P 0.55, a coin flip), all 25 -5.4u (P 0.27) -> 0045-0047 discard. Near-zero columns
  together add fit noise. S6E10 anchor (that workspace's post-mortem): winner +81u over a 315-team crowd, from a
  generative member the pools lacked; here ~+2-4e-4 equivalent. The S6E10 1st recipe (original-data replica ->
  target-first fine-tune) is already in megayak's lm_member.py, i.e. in the public banks every stacker pools.

### 2026-11-18 — stacking strategies (studies/stack_strategies/)
- User: "try a better stack strategy instead of stacking every model; prove every step with numbers; no hard
  threshold". Step 0: 0023's sklearn newton-cholesky stops ~1 objective unit short on the collinear members, and
  the stop point depends on the BLAS thread count (fold 0: -2.5u with 6 threads vs 12). Every refit now uses exact
  damped Newton, compared with `base` (0023 recipe, exact: -0.15u vs 0023).
- 23 strategies x 2 pools (full; no wide stacks = clean), all nested (0048-0098). Clean pool: selection-aware pick
  = -0.2u; nothing beats the recipe. Full pool: every gain = more weight on goodpjw2008 wide_lm (corr(beta, gain)
  +0.75; a fixed mix beats each fitted wide-weighting strategy by 4-9u). wide_lm alone +14.4u 5/5 = its leaky OOF
  again. Member contrasts are real signal: nonneg -30u, family-only -35u, two-level by family -21u (clean pool).
- Only consistent small gain: C-bag (average of the fits at all 5 C) 0052 = +1.2u vs 0023 (4/5), clean +2.8u (4/5).
  Kept as baseline under the no-threshold rule. Hedge with it: 0099 = +0.8u vs 0038 (4/5). Public: 0052 0.95297
  (-6u vs 0023, public paired SE 5.9u), 0099 0.95308 (-1u vs 0038, SE 2.9u): noise, as fixed beforehand.
- Correction: public paired SE for 0034/0038 vs 0023 is 8.3u/8.1u (kgkit --public-n 60000), not the 2.4e-05
  written on 2026-11-17: 0034's -38u public is -4.6 SE (wide stacks carry real test signal), 0038's +6u is +0.7 SE.
  The deep-mining "fake private" draws (240k of 700k without replacement) understated the SD by ~19% (finite
  population); conclusions unchanged.

### 2026-11-18 — generator LM screen on Kaggle T4 (studies/lm_generator/)
- User: GPU time is not the limit (many accounts); runs must checkpoint and continue on another account when one
  runs out; pick the best model. Choice: GPT-2 medium, compact format (same tokenizer as the generator, the largest
  GPT-2 that fits a T4 at this batch). Arms on folds 0-1, seed 42: s42 small (control, megayak's seed), m42 medium,
  n42 distilgpt2 natural text (GReaT's default). Rule fixed before results in the study README.
- Pipeline (`third_party/megayak_lm/lm_member.py` patched, `kernels/lm_tf/make_kernel.py`, `src/lm_handoff.py`):
  deadline stops save model + optimizer + scaler + RNG mid-epoch; resumed runs are bit-identical locally (three
  interruptions; a capped two-GPU session continued from its output or from a handoff dataset).
- Helper accounts have not joined the competition: their sessions read the CSVs from a private dataset
  (`lm_handoff.py data`; user approved GPU account B). Uploads from this network run 0.1-0.4 MB/s, so checkpoints
  (medium: 1.4 GB weights, 4.3 GB with optimizer) move between accounts only from the user's home network.
- Before the screen, own 11-14 T4 runs vs megayak (same code but fp16 + GradScaler instead of bf16): s11 -228u /
  -161u (folds 0/1), s12 -153u (fold 0); goodpjw2008's seed 7 -97u / -91u. Yet s11 adds +2.1u to the 0052-recipe
  stack on both folds. Medium measures 3.2x GPT-2 small per row on T4 (~16 h per fold incl. OOF).

### 2026-11-19 — generator LM screen decided (studies/lm_generator/, ledger 0100-0102)
- s42 (control) adds ~0 to the stack (-1.3u / +0.5u). m42 (medium) loses to s42 by ~10 SE on both folds and overfits
  from epoch 4 (eval .944 -> .931): rejected. n42 (distilgpt2, natural text) beats s42 (+178u / +81u) and is the first
  own LM with a positive stack gain on both folds (+4.2 +/- 2.4u, +2.8 +/- 4.2u): promoted by the pre-registered rule.
  Its eval curve still rises at epoch 8.
- Costs on T4: n42 6.7-7.1 h training + 75-80 min OOF scoring per fold; test scoring ~65 min per fold model (K=4).
- Full run: folds 2-4 + test for all five fold models in two ~9.6 h sessions, state from the f01 session's links;
  the idle T4 of the second session starts seed n43 (fill task, resumable).
- Live-log fix: the driver now echoes every eval/epoch/score line (medium's decline was invisible live).

### 2026-11-20 — n42 full run: noise-level stack value (ledger 0103, 0104)
- Folds 2-4 + test in two parallel 9.6 h sessions on two accounts (links handoff worked: 1.2 GB in 30 s). n42 5-fold
  AUC 0.94974; every eval curve rises to epoch 8. Below megayak's public LM by ~115u on folds 2-4.
- 0104 = 0052 + n42: +1.04u, 4/5, t 1.0; folds 2-4 (unseen at promotion) -0.2u. Inconclusive; baseline stays 0052.
  The screen's +4.2/+2.8u was mostly selection among three arms on the same two folds.
- n43 fill reached epoch 7.86 on fold 0, eval below n42's. Own generator LMs stay within noise of the stack (as 0016/0017).

### 2026-11-20 — LM coverage check: the channel is saturated (studies/lm_coverage)
- User: check whether the 4 public LMs already cover what an LM can add, instead of training new ones. Six 5-fold LMs
  (4 public + s11 + n42), exact 0052-recipe refits over all 64 LM subsets (+15 in the clean pool), residual and
  order-noise analyses. No ledger records (ablations of existing members).
- Without goodpjw2008's wide stacks the 4 public LMs add +46.6u (5/5); in 0052's pool +3.4 +/- 4.7u: the wide stacks
  already hold megayak and masaya (their unique share rises 10x / 3.5x when the wide stacks go).
- Saturated by the 4th LM: all 6 vs the 4 public = -1.0u in both pools (1/5); full-pool mean value of one more LM
  +2.2, +0.7, +0.2, -0.1, -0.2, -0.3u for k = 0..5. Clean-pool rise 1 -> 4 LMs fits Spearman-Brown with r 0.556 =
  the residual correlation (0.558): averaging out run noise; flat after 4. s11 costs -2.2 +/- 0.5u at every C.
- Alone, an infinite LM average would be +28u over the 4 public; in the stack the fitted ceiling is already reached.
  More column orders: < 10u on a single LM. An earlier unwritten probe (work/lm_loo_stack.py) had shown the -3.4u.
- Decision: no more LM runs (n43 abandoned), backlog #7 done. Lesson: price the channel (leave-out + subset curve on
  the existing members) before spending GPU on another member of a family the stack already has.

### 2026-11-20 — Scout: public PyTabKit NN members add +7u to 0052 (0109); 0110 replaces 0099 (studies/public_members_scout)

- User: scout whether anyone found a way to improve; if not, mine for what 0052 / 0099 do not cover.
- Board top (0.9545-0.9553) is board-fitted; the best honest public stacks are at or below 0052. wenimohamed's
  zero-fraud zones re-derived on the training folds: -30u (+0.3u when keeping the author's cutoffs). New GBDT/GLM banks
  (weni BPE, busyaprime 52) ~0; queyrusi digit CNN +0.5u on 0109 (likely scored-fold early stop): not used.
- Three PyTabKit NN members (megayak RealMLP 8 seeds = 0106, yekenot RealMLP n_ens 16 = 0107, yekenot TabM = 0108;
  our folds, last epoch, TE in fold) add +7.2 +/- 2.5u to 0052, 5/5. Without the wide stacks +8.4u; the wide-stack
  weights fall; config chosen on the other folds +5.6u; stack outer CV on seed 7 +7.3u. The two RealMLPs' unique
  parts correlate 0.83: recipe signal the pool's 11 RealMLPs lacked (why studies/realmlp_value saw no room).
- 0109 = 0052 recipe + 0106-0108: CV 0.952510, public 0.95309 (0052 0.95297). 0110 = 0099 recipe on 0109: CV 0.952573,
  +4.2u vs 0099 5/5, public 0.95316 (best public; 0099 0.95308). Public paired SE 8.5u: a check, not evidence.
- NN family saturated at 3 members (6 members +7.15u). Residual booster on 0109 (raw + counts + decimals) -4.0u.
- Decision: 0109 = new baseline; finals plan 0109 + 0110 (fallback 0052 + 0099); no GPU runs for more NN or LM seeds.

### 2026-11-20 — Own 8-seed TabM: nothing to add to 0109 (studies/tabm_seeds, ledger 0111-0114)

- User: run an 8-seed TabM on our folds with a fixed epoch count, with no scored-fold selection or leakage, and measure
  what it adds to 0109 with the scout's checks. The recipe was yekenot's (0108) on 2x T4, 0.49 GPU-hours. The design
  was fixed before the run:
  - one epoch;
  - pytabkit's required validation set = 8192 training-part rows;
  - TE cross-fitted inside the training part;
  - folds checked by sha256;
  - the member = the mean logit over the 8 seeds.
- Single seeds 0.94745-0.94846 OOF, about 99u below 0108's single seed (0.94900). Not the vocabulary (0.13% of rows)
  and not calibration (none).
- Gap check (0115/0116, seed 42 on our folds):
  - with the scored fold as validation it reproduces 0108 (OOF rank corr 0.99993, folds within 4u);
  - with training rows as validation it scores 0.94850, above all 8 seeds;
  - scored minus training is +50u (t 1.7).
  A CPU refit is bit-identical with shuffled or flipped validation labels; only an unseen validation category
  changes the model (a new init). 0108 is honest: seed luck, not leakage.
- The same refit test on 0109's RealMLPs:
  - 0106 (megayak, `stop_epoch=2`) ignores the validation labels (bit-identical refits);
  - 0107 (yekenot, best of 3 epochs) picks its epoch on them, but its log shows the metric falling every epoch, and
    keeping the last epoch is bit-identical to `stop_epoch=3`.
  None of 0109's gain comes from the scored folds' labels.
- 0111 (8 seeds) on 0109: +0.22 +/- 0.73u (3/5). Without the wide stacks +0.19u; stack outer CV on seed 7 -0.06u.
  Discard.
- Seed 0 alone: +1.04u on 5/5 folds, and chosen on the other folds among 13 configs, but it is the top of 8 draws:
  - the other seeds give -0.94..+0.16u (mean of 8 -0.13u, spread 0.59u = the paired SE);
  - a seed's 5 fold models share its random state, so its luck repeats in every fold.
  0113 (0109 + seed 0): inconclusive.
- Swap: on 0052 + the two RealMLPs, 0111 adds +1.21u and 0108 +0.93u. 0114 = 0109 with 0111 in place of 0108 is
  +0.28u, 3/5, test rank corr 0.99998: equivalent. 0109's TabM gain does not depend on 0108's validation set.
- Decision: finals unchanged (0109 + 0110). 0114 is an equivalent alternative and not needed. The PyTabKit NN family
  is closed.


### 2026-11-21 — Endgame six: the six open backlog ideas against 0109 (studies/endgame_six, ledger 0117-0132)

- Rules fixed first: a fold-0 proof of concept for anything over 2 h, gate = stack gain on 0109 > 0 with z >= 1.
- Honest own GBDT: 0026's scored-fold early stop had inflated it by ~28u. 0117 stops on an inner 10% slice instead.
- #34 (train on 90%) and #23 (multi-split averaging), GBDT and RealMLP (Kaggle, 2.1 GPU-h):
  - single models gain +30 to +60u;
  - added to 0109 they give +0.4 to +1.5u, all under 1 SE, seed-7 outer CV the same;
  - the four together (0132) give +1.82u (t 1.14). Public 0.95301 vs 0109's 0.95309: noise (paired SE ~7.5u).
  Inconclusive.
- #33 pseudo-label student: +0.85u on fold 0, -0.23u vs its plain control. PoC fail.
- #35 TabICL (60k / 150k context): fold-0 AUC 0.943, -0.49u / -0.10u. PoC fail.
- #37 class-conditional NSF flow: AUC 0.875, -1.77u. PoC fail.
- #36 distillation: the pre-registered student of 0109's margin, cross-fitted inside fold 0, beat its own teacher by
  +136u and faked +83u in the stack screen (z +9.3).
  - Cause: 5 pool members built on other splits (the two wide stacks, sadam v6 xgb/lgb, slimypunk TabPFN). Their
    model for a fold-0 row trained on other fold-0 rows, so the student carried those labels across halves.
  - The same student of a teacher without them is 47.5u below its teacher and adds +0.03u: PoC fail.
  - Rule: anything fitted on the stack's OOF values needs a teacher built only from our-split members.
- Finals unchanged (0109 + 0110). Every open idea of the backlog is now closed.


### 2026-11-23 — Scout 11-23: public GPT-2 Storyteller members (reports/recon_delta_2026-11-23.md, ledger 0133-0135)

- New public work since 11-20: board-model files (0.9555-0.9556, LB-fit); davutkursun's "0.9526 wall" confirms the honest
  plateau with 92 members; davutkursun's log (nested 0.95271, public 0.95342) adds the GBDT refit (our #34), zones
  (-30u for us) and GPT-2 Storyteller members (mojjeed seed 42; davutkursun seed 2027, 8 epochs).
- Storyteller provenance: SKF(5,True,42) in the notebook, val idx = our folds row for row; fixed epochs (the per-epoch probe
  is only logged); replica pre-trained on the 20k original rows. Members 0133 (OOF 0.95003), 0134 (0.95020).
- 0135 = 0109 + both: +4.77u, 4/5, paired SE 4.2u (t 1.13), P(better) 0.80. Inconclusive. Test rank corr 0.99937 vs 0109.
- `kgkit final pick` (0109, 0110, 0135, 0052, 0099): 0110 + 0135 E[best] 0.95260 vs 0.95258 for 0109 + 0110 (+2u, noise;
  0110's CV is inflated by the leaky wide_lm, which the simulation cannot see). 0135 is not submitted yet.
- Seed bag (backlog #41) dropped: the TPU push queued. The 2x T4 port (fp16 + loss scale; remat after an OOM at 20.6
  GiB) trained at 11.5k tok/s vs ~717k on the v5e-8, so one fold of 4 epochs would need ~11.7h. Stopped after ~40 min.
  Generator: kernels/storyteller_seeds/make_kernel.py. Finals stay 0135 + 0110.


### 2026-11-24 — Goal: top 3 on the private LB. Leaderboard read, then the two LM readings the stack lacks

- Public LB 11-24: rank 501 / 2,949 at 0.95331 (0135). The top is 0.97051, and 7 teams score 0.960-0.971, against 0.9558
  for rank 10 one day earlier. "Sean Lee" scores 0.96474 with 1 submission. Two of the top 10 are [Deleted] accounts with
  10 submissions each, and several teams have consecutive ids (17430005 / 17430007, 17425461 / 17425751 / 17425892).
  This is public-label probing, partly multi-account, and it says nothing about private. The best public notebooks
  are board-model files at 0.95569 (LB-fit). The user restated the goal: the private LB, no public fitting.
- Synthetic frauds copy no value pairs from the 339 original frauds: real pair-match rates equal the shuffled control
  (1e-4 to 2e-3), within each class too. The generator copies single values only.
- Two untested readings of the generator, both from the S6E10 winner's write-up (work/s6e10_1st.txt):
  - **replica LLR** (studies/replica_llr): the n42 GReaT replica, distilgpt2 trained on the original rows only and
    never shown a synthetic label. Its log q(x | y) at the generator's T ~ 0.7, as an honest OOF member without folds.
    A CPU fold-0 screen is running (all positives + 10k negatives, 2 orders). The values-only variant drops the
    column-name tokens; they sum to log(24!), i.e. the replica's field-order choice is ~uniform.
  - **Detective** (studies/detective): a target-last GPT-2 classifier. In S6E10 it "reads the same row in the opposite
    direction" and stacks with the Storyteller. Own version: label-last training, 2-way loss, replica init, 2 epochs.
    The TPU notebook's "anywhere" mode adds the winner's exact Detective (GReaT training read target-last).
- Gates and decision rules are fixed in both READMEs before any result. Kernels for GPU account B (2x T4 / TPU v5e-8) are
  built and dry-run locally. They wait for the account switch.

### 2026-11-25 — Replica LLR closed; Detective and anywhere-label folds 0-3 in; fold 4 on GPU account B

- **Replica LLR: closed, inconclusive** (studies/replica_llr). Full GPU run, 4.38 GPU-h, every row, 8 orders. Member
  0136 scores 0.93690 alone with no synthetic label. It adds +1.44u to 0109 (0137) and +1.35u to 0135 (0138), 4/5 folds
  up each time, t 1.48 / 1.25. Every temperature and values-only variant scores 0.936-0.937 alone. As in S6E10, a
  replica of the generator is not enough. A top-50 truncation variant is pre-registered as a fill job.
- **Detective folds 0-3** (2-way, 2 epochs): OOF 0.94208 / 0.94635 / 0.94870 / 0.94477. Fold screens +6.75 / -1.83 /
  +0.71 / -1.82u (mean +0.95u, 2/4 up). Its nearest pool members are the RealMLP banks (rho ~0.95).
- **Anywhere-label LM folds 0-3** (be_great loss, 8 epochs, GPU account C from a private copy):
  - Label-last OOF: 0.94088 / 0.94457 / 0.94819 / 0.94396, just under the 2-way Detective on every fold.
  - Label-first on fold 1: 0.94854, against 0.9499-0.9504 for the target-first LMs.
- **Fold 4** (anywhere + Detective + the top-50 replica fill): one session on GPU account B, started 06:57 (+07), ~9.5 h.
  - GPU account D queued every GPU kernel, even a no-data T4 or P100 probe, though nothing else ran there. GPU account B started at
    once.
  - GPU account D holds a private copy of the bundle too. The user approved the upload after the auto-mode classifier blocked
    the first attempt.
- Filed kgkit issue #147: `gpu push` counts in-flight runs of other registered accounts against the active account's
  plannable quota.
- **Public scout:** the 0.9557-0.9560 notebooks are board-model files. They fit a model of the public board on 131-238
  scored files and step along it, i.e. LB-fit with no private value. No new honest public members: busyaprime's 52 and
  the extra NN banks were already tested (studies/public_members_scout).
- **LM typicality (#44): discard** (studies/lm_typicality). The stack seemed to trust the n42 LM's LLR less on atypical
  rows (low log q(x)). Giving it log q(x) and z(0103) x z(lqx) cost -1.45u on 0109 (0142, 1/5 folds, t -0.67), and
  -2.62u against 0109 + 0103 alone (0141). The in-sample quintile pattern did not survive cross-fitting.
- **0143 = 0135 + replica 0136 + n42 LM 0103:** +1.82u vs 0135, 4/5 folds, P(better) 0.68 with seed noise.
  Inconclusive; a final-pick candidate. `kgkit final pick` ties every pair of 0135 / 0110 / 0143 / 0138 / 0109
  (correlation 0.999; 0110 + 0143 +1u over the current 0135 + 0110). Filed kgkit issue #148: the pick table rounds
  gains and errors to 5 decimals and never says when the top sets are tied.
- **Bug: the top-50 fill ran on the CPU.** `src/score_replica.py` defaulted to `--dev cpu`, and the Detective
  kernel's fill did not pass `--dev`. It scored 3.3 rows/s (~300 h) and saved nothing. Because it never ends, the
  fold-4 session runs to its 10 h cap (~17:00 +07). Kaggle keeps the files already written, and GPU 0's epochs held at
  47.3 min. Fixed (the scorer takes `$DEV`, and fills get `--dev` and the session deadline). The same pre-registered
  spec runs as `kernels/replica_llr/s6e11-replica-top50` on GPU account B: 2x T4, 243-290 rows/s, ~2.4 h.
- **Top-50 replica truncation: discard** (0144/0145, -0.12u on 0109). The replica's top 50 misses a real token on
  74-79% of orders, so the -30 floor adds noise.
- **Fold 4 in; 5-fold tests** (studies/detective). The fold-4 session ran to its 10 h cap because of the CPU fill, and
  Kaggle kept every file. Filed kgkit issue #149: `gpu wait --collect` skips a cap-stopped run.
  - Detective 0146 (CV 0.94432): +1.53u on 0109 (5/5, fold t 2.27) and +1.64u on 0135.
  - Anywhere LM 0147 + 0148: +1.68u on 0109 (4/5, t 2.39), although its fold screens were negative. A screen fits the
    stacker on 70k rows, so it overcharges extra columns.
  - All three are kept as members. Row-sampling z is ~1 and seed-noise z ~0.35, so the baseline stays 0109.
- **0152 = 0135 + replica + n42 LM + Detective + anywhere (both readouts): +6.0u vs 0135** (4/5, t 2.09, P(better)
  0.89), more than the sum of the single additions. Its hedge **0153** (0110's recipe on 0152) is +8.5u vs 0110 (5/5).
  Public: 0152 0.95323 (0135: 0.95331), 0153 0.95328 (0110: 0.95316). With CV and public combined, 0152 vs 0135 is
  +2.9u (P 0.75) and 0153 vs 0110 +9.4u (P 0.99). **Finals switched to 0152 + 0153** (user's choice, confirmed on
  Kaggle).
- **Leave-one-out of 0152:** replica +2.47u, n42 LM +1.71u, anywhere-tf +1.10u, anywhere-last +0.72u, Detective +0.36u.
  The replica, the cheapest family to retrain, carries the most. The **replica bag** (seeds 43 and 44, one per T4,
  pre-registered) runs on GPU account B: `s6e11-replica-bag`, queued twice, then deleted and re-pushed; ~4.5 h.
- **Replica bag: discard** (studies/replica_llr). 5.51 GPU-h. Single AUCs: r42 (12 orders) 0.93720, r43 0.93314, r44
  0.93721; pairwise Pearson 0.945-0.965. The bag 0159 scores 0.93801 alone (+11.1e-4 vs 0136). In 0152's place of 0136
  (0160) it gives -0.31u (2/5, t -0.44). The replica family is saturated in the stack: a better replica alone adds
  nothing the four LM members do not already carry.
- **kg-ideas pass** (backlog #45-#50). Forum: only TabH2O (an in-context TFM, public 0.9456 single; dropped with the
  TFM family). S6E10 write-ups: all but the 5th were already in the series recon; the 5th is "public OOF + own stack,
  trust CV". Hot notebooks are public-board fusions (0.9557-0.9569). New public OOF banks since 11-23: xiffly (11
  BPE-token XGB/CatBoost models on another split, F ~1), next2060 (GLM-boost, RealMLP), bizziberri (digit-TE trees,
  GLM). megayak's LM update adds only a fold-0 GPT-2 medium run.
- **Fresh outer split recheck** (studies/finals_hedge, backlog #46): with the stack's outer CV on SKF seed 7, 0052 ->
  0109 +7.26u (5/5), 0109 -> 0135 +5.06u (4/5), 0135 -> 0152 +4.16u (4/5), against +7.2 / +4.8 / +6.0u on our folds.
  The finals' additions hold.
- **Per-field replica LLR (#47): inconclusive** (studies/replica_llr). GPU account B 1.11 GPU-h (its last hours before the
  11-28 reset). An in-fold logistic over the replica's 24 per-field LLRs (0161) scores 0.94081 alone, +499u over the
  same orders' total. Numeric fields get weights 0.4-0.7, categorical ~1-1.9. In 0152 it adds +0.27u (0162, 4/5, t 1.19).
  Every replica form is saturated in the stack. Finals unchanged.

## 2026-11-26

- **Semi-supervised anywhere LM pre-registered** (studies/detective, commit dc6ebb9). The anywhere LM's held-out probe
  still rises at epoch 8, and 440k rows from the same generator (held-out fold + test) carry no usable label. In be_great's
  format a row without its label is its 24 fields, so the LM can train on them; no LM in the pool does. `--unlab 0.3`
  adds a fresh 30% of them to each epoch; seed 43; fold 4's second T4 trains the same seed without them as a control.
  Three kernels built (`s6e11-anyssl-f01` for GPU account C, `-f23` / `-f4` for GPU account B); CPU dry runs passed. GPU account B
  has 1.4 GPU-h until the 11-28 reset.
- **Public banks posted on 11-25** (studies/public_members_scout): kiza123123 exp06b-exp11 (17 members, among them FM,
  DCNv2 and a 2-way logistic, families the pool lacked) and adilshamim8 (6), all on our split. On the exact 0152 refit:
  singles -0.92 to +0.65u, all 23 together -3.26 +/- 2.50u (2/5). Nothing added. The only new forum thread is TabH2O,
  already dropped with the TFM family.
- **All five semi-supervised folds running** (studies/detective): GPU account C folds 0-1 (fold 0's T4 runs at 170 rows/s, so its
  last readout may need a short recovery session), GPU account D folds 2-3 (queued, re-pushed, running) and fold 4 + control
  (pushed with `--force` at the user's approval over kgkit's quota miscount, #147). Throughput 170-191 rows/s per T4.
- **Repo audit re-read:** the 5 "competition data in git" flags are false positives: 4 of our own scripts and a TabPFN
  run-metadata JSON (no features or labels), flagged as exact copies of kernel outputs that `gpu collect` brought back
  under data/ext/. No history rewrite is needed before going public. Filed plugin issue #150.
- **Public top 0.9569-0.9572 (11-25/26)** is board-fitted: six inference-only notebooks chain on goodpjw2008's "board
  model", which by its own account fits a model of the public board on 244 scored files and steps where its forecast
  rises. On top come rank extrapolation and the four zero-fraud zones that we already tested on 11-20 (-30u when
  re-derived on the training folds). No private value; nothing taken (studies/public_members_scout).
- **Mid-run probes (seed 43 SSL vs seed 42 anywhere, same epoch):** fold 0 -6/+2e-4 at epochs 4/5, fold 1 +13/+3/+1e-4
  at 4-6, fold 2 +2/-9e-4 at 4/5, fold 3 +0.5e-4 at 4. On fold 4, SSL minus the no-unlabeled control (same seed):
  -12/-15/-6e-4 at epochs 3-5. Within run noise; the K 4 readouts decide. `assemble.py --fill-test` is ready in case the
  cap cuts fold 0's last test readout (test = mean of the other four fold models, recorded in params).
- **Semi-supervised LM result: inconclusive, not pooled** (studies/detective, ledger 0163-0165). All five folds finished;
  fold 0's label-first OOF beat GPU account C's cap by ~4 min, and its cut test readout uses `--fill-test`. Members: label last
  0163 CV 0.943062 (+11.8u vs 0147, 3/5), label first 0164 0.946612 (-29.5u vs 0148, 1/5). 0152 + both = 0165:
  +0.27u, 4/5 folds, t 0.42, so inconclusive by the pre-registered rule (keep needs t >= 2). The fold-4 control moves
  as much as a new seed does. No second seed: even a doubled effect is noise. Backlog #51 done; 32.3 GPU-h. Finals
  unchanged: 0152 + 0153.
- **0165 submitted at the user's request (from main): public 0.95324** vs 0152 0.95323 (+1u; public paired SE ~1.9u).
  With CV +0.27u (t 0.42) the two are practically equivalent, so the finals stay 0152 + 0153: no change on Kaggle.

## 2026-11-30

- **Last recon** (studies/public_members_scout, 11-30 section). The public top is 0.95799, and all of it is the
  board-model chain (rank shifts, AG continuation): nothing taken. avazaku's soft "distance to fraud support", re-derived
  in-fold: +0.99 +/- 1.13u on 0152, noise. sametsssx's 58 own members (our split): three pseudo-label members sit on
  another split (F < 3) and the distill students are undocumented, so both groups are out. The clean 50 add +3.8u 5/5
  on our folds and +4.6u 4/5 on the outer seed-7 split: the first public bank since 11-23 that adds to 0152.
- **0216** = 0152 + clean 50: CV 0.952644 (+3.8u, P 0.75). **0217** = the hedge recipe on 0216: CV 0.95268 (+2.7u vs
  0153). Both inconclusive. Submitted at the user's request (first try at 06:00 UTC failed: network down on all hosts):
  **0216 public 0.95319** (-4u vs 0152, paired SE 8.2u), **0217 public 0.95327** (-1u vs 0153, SE 4.1u). CV + public
  combined (inverse-variance): 0216 vs 0152 +1.4 +/- 4.0u (P 0.64), 0217 vs 0153 +0.7 +/- 2.9u (P 0.60).
- **0216's gain on six stack splits** (ours, seeds 7/11/2024/31337/99): +3.8, +4.6, +4.1, +5.2, +6.0, +4.4u, all positive
  (studies/public_members_scout). The public dips (-4u / -1u) are within the board's noise (SE 8.2u / 4.1u).
- **Audit of 0216/0217: clean, no leak; gain optimistic** (studies/public_members_scout). About 60% of the +3.8u sits in
  members with all-fold tuning/selection or unknown NN stop rules. The honest gain is about +1-3u (P ~0.6). Test
  predictions match 0152's at Spearman 0.99982, so the private downside is small either way.
- **Finals 0152 + 0217** (user's choice, confirmed on Kaggle with `kgkit final`): one stack without the sametsssx bank
  and one hedge with it, so the picks split across that uncertainty. Previously 0152 + 0153.
