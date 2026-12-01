# playground-series-s6e11 — recon ("Predicting Credit Card Fraud")

First recon 2026-11-14 (no Bash: GitHub repos and data files only). **Re-recon 2026-11-16 with the Kaggle CLI
2.2.5** (installed in the `ps-s6e11` env, authenticated as the main account): the competition pages (saved
to `reports/pages/`), `submission-limits`, the full leaderboard (`kgkit standing`), the top 25 notebooks by
score and by votes, and all 23 forum topics (`kgkit discussions sync`, the 13 substantive threads read in
full). Every fact that was **[UNVERIFIED]** in the first recon is now checked; changes are marked **(changed)**.

## TL;DR
- **Task:** binary classification on synthetic tabular data. Predict `is_fraud` (1.67% positive, ~11.7k
  positives in 699,960 train rows). **Metric: ROC AUC** (official evaluation page). Submit `id,is_fraud`
  probabilities; only the ranking matters.
- **What wins honestly:** the signal is close to additive. A GLM on nested per-value + digit-key target
  encodings carries ~95% of it; 4-leaf GBDTs boosted from the GLM logit add ~+0.0006; a **target-first
  GPT-2 LM** is the single most valuable diverse member (one LM is worth more than 38–70 tree/GLM members in
  three independent stacks). Honest ceiling of the public members: **~0.9526 nested CV** (goodpjw2008's
  wide LM stack, 0.95257). Ours: 0007 = 0.95233 nested / 0.95292 public.
- **The public top is LB-fitted (changed):** the 0.9542 tier (goodpjw2008 "LM Ladder", areebbb "Two
  Families", asteriospanoras) is built from probe ladders steered by a *regression model of the public
  board* fitted on 50–76 scored files. Their own authors say the CV-best version scores 0.95387 public and
  that the 0.9542 files are expected to **lose ~5 points (5e-5) on private** against their CV-led files.
- **Biggest risks:** (1) public-board noise ±0.003 for a single file, ±0.0003 for a close pair (yashteotia,
  300 resamples of 60k rows); the top band will reshuffle. (2) Fitting the public 20%: simulated probing gives
  +0.00027 public / −0.00010 private (discussion 757897). (3) Leaky TE: CV 0.98 vs held-out 0.87.
- **Next 3 levers (changed, given where we stand):** (1) new *different-family* public members we do not
  pool yet: RealMLP/TabM/spline-GLM banks (alexchilton, davutkursun, yekenot RealMLP 0.95151 public) and
  amanatar's 16-model q17 bundle; (2) a 2nd GPT-2 seed / GPT-2-medium-style LM (the only ladder rung that
  won on both boards per asteriospanoras); (3) finals = one nested-CV-best stack + one hedge, never a
  probe-ladder file.

## Metric
- Official text (`reports/pages/evaluation.md`): *"Submissions are evaluated on area under the ROC curve
  between the predicted probability and the observed target."* **Verified.**
- Implementation: `sklearn.metrics.roc_auc_score(y, p)`; `src/metric.py` is a rank-based AUC.
- Rank-only metric: calibration, thresholds and class weights do not matter. Blend in **logit-rank space**;
  a logistic stack on logit-ranks beats hill climbing, NNLS, pairwise-AUC weights, gated experts and
  nonlinear meta-models by 2–56e-5 on nested CV (asteriospanoras v11, davutkursun V9, yashteotia).
- Submission format: `id,is_fraud`, 299,984 rows, test ids start at 699960.

## Data
| File | Rows | Columns |
|---|---|---|
| train.csv (98.5 MB) | 699,960 | `id` + 24 features + `is_fraud` (float 0.0/1.0) |
| test.csv (41.1 MB) | 299,984 | `id` + 24 features |
| sample_submission.csv (8.4 MB) | 299,984 | `id,is_fraud` |

- Data page (verified): train and test were *"inspired by"* **Credit Card Fraud Detection 2026**
  (`uditjain13/credit-card-fraud-detection-2026`); *"Feature distributions are close to, but not exactly the
  same, as the original."* The original card says it is itself fully synthetic (NumPy-generated; `gen.py`
  not included; discussions 754664, 758312).
- Features (24): 6 continuous numerics with ≤2 decimals (`amount_usd`, `hours_since_last_txn`,
  `distance_from_home_km`, `account_balance_usd`, `velocity_score`, `merchant_risk_score`), 7 integer counts
  (`txn_count_last_24h`, `card_age_months`, `customer_age`, `cvv_retry_count`, `time_of_day_hour`,
  `day_of_week`, `prior_disputes`), 5 string categoricals (`merchant_category`, `card_type`, `auth_method`,
  `channel`, `device_type`), 6 boolean strings (`is_foreign_transaction`, `is_new_merchant`, `used_vpn`,
  `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`).
- One row = one transaction; no customer/card id. No missing values, no duplicates, adversarial AUC 0.4985
  (our EDA, `reports/eda.md`).
- Generator fingerprints (discussion 759313): `account_balance_usd` has ~43k distinct values, one repeats
  974 times, and repeated values carry their own fraud rate (0.87%–2.46% in the top 10); the first decimal
  digit of `hours_since_last_txn` / `velocity_score` shifts the fraud rate 1.75x (chi² p<1e-57). These are
  what per-value and digit-key TE exploit.
- "Impossible" channel × device pairs (POS + Windows PC, Online + POS Terminal, ...) also occur in the
  original data, at fraud rates 1.2–2.1% (discussion 754866). Keep them; nothing to clean.

## Rules & constraints (all verified 2026-11-16 from `reports/pages/rules.md` and the API)
| Item | Value |
|---|---|
| Code competition | No: CSV upload |
| Daily submissions | **10 (changed from the assumed 5)**: rules 2.2.a; `submission-limits` returns `numAllowedNow: 10` |
| Final selections | 2 (rules 2.2.b) |
| Start / deadline | 2026-11-01 / **2026-11-30 23:59 UTC** (timeline page) |
| Entry and team-merger deadline | Same as the final deadline (2026-11-30) |
| Team size | Max 3; merged team's submission count must be ≤ 10 × days running |
| External data | **Allowed** if public and free / "reasonably accessible to all" (rules 2.6); public OOF banks and the original data qualify |
| Accounts | Submissions from one account only (rules 3.5.a); no private sharing of code/data outside the team (3.5.d, 3.6.a) |
| Data licence | CC BY 4.0; data must not be redistributed to non-participants (rules 2.4.b) |
| Prizes | Kaggle merchandise for 1st–3rd, once per person across the series. No medals or points (Playground) |
| Winner obligations | Deliver training + inference code and environment description (rules 2.8) |
| Public/private split | Not stated on any page. Public notebooks assume 20% / 80% (60k / 240k rows); kept as an assumption |

## Validation plan (unchanged; frozen)
- **StratifiedKFold(5, shuffle=True, random_state=42)** on `is_fraud` → `data/folds.csv`. This is the
  community's shared split: every public OOF bank uses it (checked row for row on 2026-11-14), so public
  members are poolable as long as each source's fold column is checked again.
- Stacks are scored by **nested CV** (stacker fitted on 4 folds, scored on the 5th). Treat gains under the
  ROPE (2e-4) as noise; paired per-fold deltas decide.
- All target encodings nested inside the training folds. Measured cost of getting it wrong: fold 0 "scores"
  0.981 (yashteotia) / CV 0.9828 vs held-out 0.8675 (davutkursun). A label-shuffle test should give ~0.5.
- CV↔LB for honest pipelines tracks well: yashteotia 0.95110 / 0.95110, davutkursun across 5 submissions
  same direction, zohrab within ±30e-5 over 5 submissions, ours 0.95233 → 0.95292.

## Leaderboard (2026-11-16, `kgkit standing`)
- **1,927 teams.** #1 0.95931, #2 0.95725, #3 0.95568, #4 0.95499, then a dense band: ~0.9544 (#5–#10) and
  a copy band at **0.95426** (≥6 teams at exactly that score), sitting just above the best public notebooks
  (0.95421–0.95422).
- **Us: rank 337 / 1,927 (top 17.5%), 0.95292** (0007). The honest public-member ceiling (~0.9526 nested,
  ~0.9530 public) sits around rank 300–350; everything above ~0.9535 is a probe ladder or a blend of them.
- #1–#4 are 0.0008–0.0050 above the public notebooks. Nothing public explains them; at public noise ±0.003
  for a single file, part of that can be luck on 60k rows, the rest unpublished members or heavier public
  fitting. Not reachable by any honest lever we have measured.

## Prior art
### Notebooks (score = Kaggle's best public score on record; claims in titles marked)
| Notebook | What it is | Public |
|---|---|---|
| asteriospanoras/s6e11-lb-0-95422-this-score-is-not-real | Rebuilds every public ladder byte for byte and scores each step on nested OOF. Its own `submission.csv` is steered by a public-board model; expected −5e-5 private vs its parent. Writes a CV-backed alternative | 0.95422 |
| goodpjw2008/s6e11-lm-ladder-public-and-cv-up-lb-0-95421 | Inference only. Public-score *forecast model* fitted on 44–76 scored files picks probes (9 of 12 went up). `submission_cv.csv` (best OOF) = 0.95387; the 0.95421 file is −25e-5 on OOF vs its CV-led file | 0.95421 |
| areebbb/s6e11-two-families-one-blend-lb-0-95421 | Inference only: 90% goodpjw2008 ladder file + 10% alexchilton stack (rank corr 0.983), found after 8 probes in a day | 0.95421 |
| alexchilton/credit-card-fraud-lb-0-9539-shallow-tree-stack (62 votes) | Trains LGBM/XGB/Cat shallow trees, spline GLM, **RealMLP, TabM** on the shared folds; OOF bank published as `alexchilton/s6e11-oof-predictions`. Own honest stack **0.95260** public; title score is a 90/10 mix with a ladder file | 0.95417 |
| bhuvannr2006/s6e11-lm-ladder-forecast-the-board | Same forecast-the-board ladder | 0.95419 |
| amanatar/s6e11-2nd-order-curved-ladder-probit | Loads its final file from a non-public dataset; its "rank-1 q17 meta bundle" dataset holds the 0.95370 file plus **16 public models with OOF** | 0.95390 |
| yashteotia/s6e11-beginner-expert-lb-0-95306 | Score ladder 0.94187 → 0.95110 self-trained (table below); pooled 72 public members 0.95214 nested; public-probe simulation | 0.95306 (author) |
| zohrab/s6e11-honest-glm-offset-lm-stacking-0-95285 | Honest nested ablation, every public asset SHA-checked | 0.95285 |
| davutkursun/s6e11-what-worked-what-didn-t | Controlled ablations; RealMLP + GLM-boost XGB; bank stack 0.95206 nested | 0.95264 |
| yekenot/ps-s6-e11-realmlp-pytabkit / -realmlp-pytorch | **Best single NN in public: RealMLP** (pytabkit) | 0.95151 / 0.95119 |
| megayak/s6e11-per-value-digit-te-shallow-tree-stack | Per-value + digit TE shallow-tree stack; author of the GLM-offset recipe and the target-first LM we vendored | 0.95226 |
| malyshevdanil/fraud-signal-lab-gpt-2-and-glm-fusion | GPT-2 target-first LM + GLM | 0.95370 |
| evgendvorkin/s6e11-deep-eda-artifacts-xgb-oof-0-950285 (73 votes, most voted) | Deep EDA of generator artifacts; XGB OOF 0.950285 (claim) | — |
| philippsinger/tabpfn-3-5-starter | TabPFN 3.5 | 0.94901 |

### The honest score ladder (discussion 755149, yashteotia, our folds)
| Step | 5-fold CV | Gain |
|---|---|---|
| Logistic regression, raw | 0.94187 | |
| LightGBM 31 leaves | 0.94663 | +0.00476 |
| LightGBM 4 leaves | 0.94771 | +0.00108 |
| + per-value TE (nested) | 0.94884 | +0.00113 |
| + digit keys (int, int/10, tenths, cents, leading digits) | 0.95031 | +0.00147 |
| + seed-bagged encodings (3 seeds) | 0.95051 | +0.00019 |
| + boosting from a GLM (4-leaf trees on the GLM logit) | 0.95106 | +0.00056 |
| stacked rank blend | 0.95110 | +0.00004 |
| + 72 public members (logistic stack on logit-ranks) | 0.95214 nested | |

Our 0001/0003/0004/0008 reproduce these steps (0.94646 / 0.94770 / 0.94965 / 0.95026).

### Discussion insights (all 23 topics indexed; ids are `/discussion/<id>`)
- **One LM beats dozens of trees** (755149, 759450, 759313): removing masayakawamata's GPT-2 costs −0.0004
  nested; any other single source ≤ −0.0001. In zohrab's stack one GPT-2 added +64e-5, 38 tree/GLM/MLP models
  +17e-5. In davutkursun's stack megayak's LM gets weight 0.49, RealMLP 0.23, trees ~0.
- **Saturation is measurable** (759450): re-stacking the 201-member wide stack with own models −1.8e-5, with
  another GPT-2 −17e-5. Matches our 0010–0019 (every new member within ±3e-5 of 0007).
- **Probing the public board** (757897): 50 random 3% tilts kept when public AUC rises → +0.00027 public,
  −0.00010 private (60 runs). Stacks disagree more on test than on OOF (1 − corr 21e-4 vs 78e-4), because
  test files are refits/fold means; **averaging two independently built stacks** cost nothing in CV and
  scored 0.95306 public, chosen by CV alone. Useful cheap hedge for finals.
- **Tree size** (759313 V6): on encoded inputs 2 leaves 0.94908, 3: 0.94906, 4: 0.94892, 8: 0.94794,
  64: 0.94577. Once the encodings are in, smaller trees are better.
- **Original data** (759313, 755149): appending it hurts (−0.00028); a logistic regression fitted on only
  the 20k original rows scores 0.934 on train; inside the original data LR beats LightGBM (0.945 vs 0.921).
  It is a near-logistic generator, which is why shallow trees and GLMs win.
- **Frequency counts** +0.00026 (759313); hand-crafted flags, auth × CVV, 45 pair keys ≈ 0 (759313, 759450).
- **XGB Optuna** prefers depth 3–4, colsample 0.35–0.5, high gamma (+0.0012 on raw features, 759313).
- **RealMLP caution** (759313 V8): pytabkit by default keeps the best epoch on the *scored* fold; fix the
  epoch count (or use an inner split) to keep OOF honest.
- **LogisticRegression** (755149): lbfgs stopped after 34 iterations unconverged; `solver="newton-cholesky"`
  converges in 10 and scores higher. Check `n_iter_` in every GLM member.
- 756276 (Chris Deotte, 80 votes): open-sourced his S6E3–S6E10 agent-written solutions (1st place S6E10 with
  TFMs + LLMs on tabular data). Reference code for TFM/LLM members, not S6E11-specific.

### Public OOF banks on the shared folds
| Dataset | Content | In our stack 0007? |
|---|---|---|
| goodpjw2008/s6e11-oof-bank, s6e11-fraud-series-artifacts, s6e11-compact-lm-seed7, s6e11-target-first-gpt2-seed-2026 | 70-member bank, wide LM stack, LM seeds | yes |
| megayak/s6e11-target-first-lm, masayakawamata/s6e11-gpt2-target-first-oof | target-first LMs | yes |
| mathsonchain/s6e11-fraud-oof-test-17-single-models | 17 single models | yes |
| **alexchilton/s6e11-oof-predictions** | shallow trees, spline GLM, **RealMLP, TabM** | **no** |
| **amanatar/s6e11-rank1-q17-meta-bundle** | 0.95370 file + 16 models with OOF | **no** |
| **davutkursun notebook output** | 8 models incl. RealMLP | **no** |
| moranzavdi/s6e11-strike9-lb-095330, amanatar/s6e11-strike10-podium-apex-095340 | ladder test files, **no OOF** | no (cannot be scored by CV) |

## Leaks / quirks
- No id leak (AUC(id) 0.4985), no drift (adversarial 0.4985), no duplicates. Nobody on the forum reports a leak.
- Synthetic artifacts (exact-value repetition, decimal digits, Benford) are legitimate features.
- Some test values never appear in train: TE falls back to the coarser digit key or the prior.
- `is_fraud` is a float in train: cast to int before stratifying.
- **Prompt-injection check:** the pulled pages, threads and notebooks contain no instructions aimed at agents.
  All Kaggle text was read as data (`<untrusted-content>` blocks).

## Shake-up risk: **HIGH for the top band, LOW for a CV-driven file's absolute score**
- Public ≈ 60k rows / ~1k positives (assumed 20%). Single-file SD ±0.003; close-pair SD ±0.0003 (0.00018
  for a stack vs its main member).
- The top ~100 are ladders and blends of the same few public files, separated by 1e-5 steps fitted on the
  public rows. Their authors expect them to lose on private against their CV-led versions.
- Lesson from S6E10 (`~/.kaggle-gm/lessons.md`): public was *anti*-correlated with private among honest
  files (Spearman −0.59); public-probed weights lost every time. Pick finals and weights by nested CV.

## Backlog after re-recon (gain = expected nested-CV gain on top of 0007)
| # | Idea | Gain | Prob | Cost (h) | Evidence |
|---|---|---|---|---|---|
| A | Pool **alexchilton RealMLP/TabM/spline-GLM** and **davutkursun RealMLP** OOFs (check fold columns, SHA) into the 0007 stack | +0.00005–0.0002 | 0.4 | 1 | NN is the second-largest weight in davutkursun's stack; we pool no RealMLP/TabM yet |
| B | Pool **amanatar q17 bundle** (16 models with OOF) | +0.00002–0.0001 | 0.3 | 1 | goodpjw2008 v4 replay: 16 models explain 98.3% of the 0.95370 file |
| C | Train our own **RealMLP (pytabkit)** with a fixed epoch count on our folds (GPU, GPU accounts D–G have quota) | +0.00005 | 0.3 | 3 | yekenot 0.95151 public, best public NN; our torch MLP 0012 adds −3e-06 |
| D | **Average two independently built stacks** (0007 + a second stacker on a different inner split / member subset) as a final-pick hedge | ~0 CV, lower test variance | 0.6 | 1 | 757897: 0.95262 vs 0.95261 CV, 0.95306 public |
| E | Second GPT-2 seed or a larger target-first LM, if any account has 7+ GPU-h per fold left | +0.00003 | 0.2 | 30 GPU-h | "two-seed rung" is the only ladder step that won on both boards; but our own LM seed 11 added −2e-05 |
| — | **Do not**: build on Strike 9/10 or ladder files, fit blend weights on the public board, or add more tree/GLM variants | | | | 757897, asteriospanoras, 759450, our 0009–0019 |

## Fit for the user's goals
Playground: no medals or points; merchandise for the top 3 only. The top 3 are 0.0028–0.0064 above our
honest 0.95292, above any honest stack anyone has published. A podium needs either unpublished members or
public-board fitting, and the second loses on private. Realistic goal: **a robust honest finish around the
top 10–15% after the shake-up**, as the ladders above us fall back. Two finals: (1) best nested-CV stack;
(2) a hedge that averages two independently built honest stacks, or the best CV-backed file with a new
member family, **not** a ladder file. 14 days left, 10 submissions/day: the budget is not a constraint;
honest CV is.

## Sources
- Competition pages via `kgkit pages` (`reports/pages/`): abstract, evaluation, data-description, timeline,
  prizes, rules.
- `kaggle competitions submission-limits --json`, `kgkit standing` (2026-11-16), `kgkit kernels top`
  (score and votes; logs in `work/logs/recon_kernels_*.log`), pulled notebooks in `work/ref/`.
- Discussions 756276, 754659, 755149, 754866, 759313, 759450, 758700, 757897, 758312, 754664, 756403,
  759246, 759058, 755884 (`kgkit discussions read <id>`; raw text in `work/recon_disc/`, not committed).
- First-recon GitHub sources: mrjohnsonsea, elm-as/PCCF, jamesaycheese, Geek-Data-AI-ML-Research,
  elevenp1gff, t1tsl0ver, BTwiiin, Nguyen-XuanTung, abdallahh07 (all `github.com/<owner>/...`).

## 2026-11-17 delta recon (reports/recon_delta_2026-11-17.md, reports/prior-art.md)

- LB: 2,041 teams; top 0.95960 / 0.95837 / 0.95568; rank 100 = 0.95422 (ladder band), rank 300 = 0.95330; us 342nd
  at 0.95303. No new forum topics since 11-15; no new honest technique moving a stack by more than a few 1e-5.
- New banks: dariushafshar/s6e11-gpu-oof-members (digit transformer, LM, CatBoost; author measured -0.5e-5 on his
  stack), amanatar sovereign vault (mostly held members, partly public-tuned). Not on our folds: azizdzhon (10-fold).
- goodpjw2008's `wide_lm_stack_nested` (a member of 0023, weight +0.44) scores 0.95257 alone, +14.4e-5 over 0023, 5/5
  folds. Checked: its 201 inputs include 36 alexchilton members (early stopping on the scored fold, the reason 0020
  was discarded), sameershaikh27 `gb10_*` (10-fold split, like the dropped q17_sameer_glm10f) and
  masayakawamata's public-stack outputs (stack-level OOF). Its public file scores 0.95298 vs our 0.95303, against a
  predicted +14e-5. Read it as OOF inflation, not a lever; it also means 0023's own CV is partly inflated by it.
- Prior art (reports/prior-art.md): level-3 fit of frozen stack + near-miss own members; soft pseudo-labels from a
  teacher that never saw the scored fold; weak/partial-feature members as a group; generator-temperature check;
  hedge the 2nd final with an independently built stack. Avoid: hard PL, distilling from OOF/public stacks,
  nonlinear meta-learners, LB tilts, appending original rows.
