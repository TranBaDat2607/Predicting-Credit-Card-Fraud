# playground-series-s6e11 — recon ("Predicting Credit Card Fraud")

Recon date: 2026-11-14. Bash/Kaggle CLI was **not available** to this recon (permission denied), and the
Kaggle website pages are JavaScript-rendered: WebFetch returned only page titles. Facts below come from
(a) the downloaded data files read directly, and (b) 8+ public GitHub repos of S6E11 participants. Items
marked **[UNVERIFIED]** must be confirmed with `kaggle competitions submission-limits ... --json` /
`kgkit pages` or the website.

## TL;DR
- **Task:** binary classification on synthetic tabular data. Predict `is_fraud` (rare, **1.67%**
  positive, about 11.7k positives in 700k train rows). **Metric: ROC AUC**. Submit `id,is_fraud`
  probabilities (ranking is all that matters).
- **What wins here:** shallow GBDTs (LightGBM `num_leaves`≈4, depth 3–4) plus **digit/value-level target
  encoding** of the quantized numeric columns (measured +0.0026, the single biggest lever reported), a
  **"target-first" GPT-2 / LM over serialized rows** (+0.0018), and logit/rank-space blending of many
  diverse members. Raw GBDT OOF is about 0.946; strong self-built stacks about 0.9527; public LB top is
  about 0.9533–0.9539.
- **Original data:** generated from Kaggle dataset **"Credit Card Fraud Detection 2026"**
  (`uditjain13/credit-card-fraud-detection-2026`, ~20k rows). Reported value: small. Value-lookup
  features gave +0.00015, and appending its rows as training data gave nothing.
- **Biggest risks:** (1) the top of the public LB is a blend-of-public-blends race separated by 1e-5.
  That is far below public-LB noise (estimated ±0.00035), so expect **high rank shake-up at the top**.
  (2) Overfitting to the public LB by using fitted blend weights. (3) Leaky target encoding: one author
  measured +0.030 CV inflation from naive TE.
- **First 3 experiments:** (1) 5-fold stratified LightGBM baseline at num_leaves=4 vs 31 on raw features
  (expected about 0.946). (2) Add OOF-nested digit-prefix / exact-value target encodings (expect +0.002
  to +0.003). (3) Add original-data value lookups and an XGB/CatBoost member, then rank/logit blend.

## Metric
- **ROC AUC**, higher is better. It was stated in every S6E11 repo found (mrjohnsonsea, elm-as/PCCF,
  jamesaycheese, abdallahh07, BTwiiin, t1tsl0ver, Nguyen-XuanTung, elevenp1gff). The official Evaluation
  page text was not retrieved [UNVERIFIED verbatim].
- Implementation: `sklearn.metrics.roc_auc_score(y, p)`, or `kgkit` metric `auc`.
- Only the ranking of predictions matters, so calibration and thresholds are irrelevant. Blend in
  **rank or logit space**. One author measured logit blend 0.95302 vs rank average 0.95297 on the
  public LB.
- Submission format (from `data/sample_submission.csv`):
  ```
  id,is_fraud
  699960,0.016699525687182123
  ```
  The constant 0.0166995 equals the train prior. 299,984 rows; ids continue from train (test ids start
  at 699960).

## Data
| File | Rows (per repos) | Columns |
|---|---|---|
| train.csv (98.5 MB) | 699,960 | `id` + 24 features + `is_fraud` (stored as float `0.0`/`1.0`) |
| test.csv (41.1 MB) | 299,984 | `id` + 24 features |
| sample_submission.csv (8.4 MB) | 299,984 | `id,is_fraud` |

File sizes come from an earlier `kaggle competitions files` call (created 2026-08-31). I read the
headers and first rows myself. Row counts are from repos (jamesaycheese, elevenp1gff, mrjohnsonsea all
agree). I did not count them locally.

Features (24):
- Numeric, continuous (2 decimals max): `amount_usd`, `hours_since_last_txn`, `distance_from_home_km`,
  `account_balance_usd` (~50k unique), `velocity_score` (666 unique), `merchant_risk_score` (950 unique).
- Numeric, integer/count: `txn_count_last_24h`, `card_age_months`, `customer_age`, `cvv_retry_count`,
  `time_of_day_hour`, `day_of_week`, `prior_disputes`.
- Categorical (string): `merchant_category` (Groceries, Online Retail, Utilities, Electronics,
  Healthcare, Fuel, Travel, Gaming, ...), `card_type` (Visa, Mastercard, RuPay, ...), `auth_method`
  (OTP, PIN, 3D Secure, No Authentication, ...), `channel` (POS, In-App, Online, ATM, Contactless,
  ...), `device_type` (iPhone, Android Phone, Tablet, Windows PC, POS Terminal, ...).
- Boolean (`True`/`False` strings): `is_foreign_transaction`, `is_new_merchant`, `used_vpn`,
  `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`.
- Unit of prediction: one transaction. There is no customer/card id, so no natural grouping.
- Split construction: random (Playground standard). elevenp1gff checked 10 id blocks for drift: max
  |z| = 0.014, homogeneous. Still run `kgkit adv` to confirm.
- Strongest single features (single-feature AUC, jamesaycheese): `merchant_risk_score` ~0.75,
  `velocity_score` ~0.71, `cvv_retry_count` ~0.71, `is_new_merchant` ~0.64.
  `cvv_retry_count>=1` is 8.27% of rows but 48.8% of fraud. `cvv_retry_count=2` has about 25x the base
  rate (elevenp1gff).

## Rules & constraints
| Item | Value | Status |
|---|---|---|
| Code competition | No (CSV upload) | Playground convention; sample_submission upload format [likely] |
| Daily submissions | 5 | [UNVERIFIED] Playground default. Run `kaggle competitions submission-limits` |
| Final selections | 2 | [UNVERIFIED] |
| Deadline | **2026-11-30 23:59 UTC** | [UNVERIFIED]. Monthly Playground convention (Nov 1 to Nov 30). No source found |
| Team size / merger deadline | unknown | [UNVERIFIED]. Playground usually allows teams up to 3 and a merger deadline ~1 week before end |
| External data | Original dataset used openly in public notebooks | [UNVERIFIED] on the rules page. Playground normally allows freely available data |
| Prizes / medals | Swag for top 3 ("3 Swag", elevenp1gff). **No medals** (Playground) | partly verified |
| Rules acceptance | An earlier `kaggle competitions download` returned **403**. The rules may not have been accepted for this account (data later appeared in `data/`, so possibly resolved) | confirm |
| Participants | ~1,100–1,300 teams (elevenp1gff: 1,103; elm-as: rank 26 of 1,294) | repos |

## Validation plan
- **5-fold StratifiedKFold on `is_fraud`, fixed seed, saved to `data/folds.csv`**, shared by every
  model so OOFs are blendable. Use 10 folds or repeated 5-fold for final blend-weight decisions.
- Rationale: test is a random i.i.d. split of the same synthetic generator (no time, no groups, id
  blocks homogeneous). OOF AUC on 700k rows / 11.7k positives is a far better estimate than the public
  LB (~60k rows / ~1k positives).
- Noise floor: with ~11.7k positives, OOF AUC SE is roughly 0.001 in absolute terms, but paired
  differences between correlated models are much tighter. Use paired bootstrap (`kgkit compare`) and
  treat gains under 0.0002 as noise (rope set to 0.0002).
- **All target encodings must be nested inside the training folds** (elm-as measured about 0.030 CV
  inflation from naive TE). Original-data lookups are safe (an external table).
- CV vs LB: self-built pipelines track closely (elevenp1gff: OOF 0.95277 vs LB 0.95285; elm-as: OOF
  0.9486 vs LB 0.94835). Ranking among *similar* candidates was only moderately consistent (Spearman
  0.70; the OOF-best was LB-worst of 5), so do not chase LB differences under ~0.0003.

## Prior art
### Public notebooks / repos (scores are authors' claims unless noted)
| Source | Approach | CV / OOF | Public LB |
|---|---|---|---|
| Kaggle code tab, score-sorted (via search snippet) | "LB 0.95354" copy of Areeb Ali's notebook; top scores ~0.9539 | — | ~0.9535–0.9539 |
| [moranzavdi "S6E11 Grandmaster Ladder LB 0.95330"](https://www.kaggle.com/code/moranzavdi/s6e11-grandmaster-ladder-lb-0-95330) (mirrored at [Geek-Data-AI-ML-Research](https://github.com/Geek-Data-AI-ML-Research/Predicting-Credit-Card-Fraud)) | Loads a **frozen CSV** (does not retrain). Stack of public OOF banks, rank-logit PCHIP mapping, NADE/kNN/graph/LM members | not given | 0.95330 |
| [areebbb "Wide Stack + Shallow-Tree Fusion · 0.95300"](https://www.kaggle.com/code/areebbb/s6e11-wide-stack-shallow-tree-fusion-0-95300) | wide stack of public members + shallow trees | ? | 0.95300 |
| [sameershaikh27 "Wide Pooled Stack · Every Bank Found"](https://www.kaggle.com/code/sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found) | pooled stack of public OOF banks | ? | ? |
| [malyshevdanil "Fraud Signal Lab (GPT-2 and GLM fusion)"](https://www.kaggle.com/code/malyshevdanil/fraud-signal-lab-gpt-2-and-glm-fusion) | GPT-2 LM over serialized rows + GLM | ? | ? |
| [elevenp1gff/s6e11-credit-card-fraud](https://github.com/elevenp1gff/s6e11-credit-card-fraud) | Digit-prefix TE (+0.0026), GPT-2 target-first (+0.0018, 5-fold OOF 0.9493 alone, ~20h on NPU), logit blend 0.6 self + 0.4 public stack | 0.952765 | 0.95302 (rank 20/1103) |
| [elm-as/PCCF](https://github.com/elm-as/PCCF) | Cents/tenths/Benford digit features, nested Bayesian TE (m=20), shallow LGBM (depth 3, 8 leaves) / CatBoost (depth 4, l2=12) / XGB (depth 3), Nelder-Mead rank-logit blend | 0.9486 (own) | 0.94835 own; 0.95331 with public blends (#26/1294) |
| [jamesaycheese/kaggle-credit-card-fraud](https://github.com/jamesaycheese/kaggle-credit-card-fraud) | 5-fold stratified. LGBM 0.94499 / CatBoost 0.94548 / XGB 0.94659 raw; +orig lookups 0.94674; +in-fold TE of features and 28 pairs 0.94740 | 0.947x | 0.94843 |
| [t1tsl0ver/nov_swag_kaggle](https://github.com/t1tsl0ver/nov_swag_kaggle) | LGBM num_leaves=4; 165 engineered features hurt (0.9408 vs 0.9462) | 0.946175 | — |
| [BTwiiin/fraud_detection](https://github.com/BTwiiin/fraud_detection) | CatBoost 0.946094; 3-model blend 0.946414 | 0.9464 | — |
| [mrjohnsonsea/playground-series-s6e11](https://github.com/mrjohnsonsea/playground-series-s6e11) | XGB tuned depth 3, lr 0.044, ~1300 trees, spw 2.3 | 0.9472 (5-fold) | — |

Public Kaggle datasets carrying OOF/test banks (inputs to the top stacks):
`goodpjw2008/s6e11-oof-bank`, `goodpjw2008/s6e11-fraud-series-artifacts`,
`moranzavdi/s6e11-strike9-lb-095330`. Also credited are members by megayak and masayakawamata
(target-first LM / shallow trees), sadamtorres (TabPFN-GBDT), alexchilton (OOF bank), and Chris Deotte
(target-first idea).

### Key discussion insights
- **discussion/755149** (cited by t1tsl0ver): LightGBM with **4 leaves beat 31 leaves** on the same 5
  folds. Shallow trees are consistently better (elm-as: deeper trees lose ~0.002). I could not read the
  thread itself.
- **"Target-first" LM** (credited to Chris Deotte): serialize each row as text with the target token
  first and train GPT-2. My interpretation, unverified: the LM then scores p(x|y) for y∈{0,1}, i.e. a
  generative classifier that captures the generator's joint structure. It is diverse from GBDTs.
- Values are quantized (≤2 decimals). Digit-level / exact-value target encoding exploits
  synthetic-generator artifacts. 26% of digit prefixes have a single row, so heavy smoothing is needed
  (α=100 prior 0.0167 in elevenp1gff).
- What did not help (elevenp1gff, measured): 75 hand-crafted interactions −0.0024; quantized columns
  as LightGBM native categoricals −0.018; native cat + TE −0.011; hard pseudo-labels 0.9505→0.9478;
  fitted blend weights (NNLS/greedy/stacking) worse on LB than fixed weights; TabPFN +0.000001;
  ExtraTrees/RF far worse (0.935/0.929).
- Kaggle forum topics were not indexed (`kgkit discussions sync` needs Bash). Re-run it for the latest
  threads.

### Similar past competitions
Prior Playground binary-AUC episodes with an "original" dataset (e.g. S4E1 Bank Churn, S4E10 Loan
Approval, S5E7 Introvert/Extrovert, S6E2 Heart Disease) were won by GBDT ensembles (LGBM/XGB/CatBoost)
plus target/count encoding of value-level artifacts, NN (MLP/RealMLP) diversity, and hill-climbing or
ridge stacks over many OOFs. Gains from original data are usually small but positive. The
`solution-researcher` agent can go deeper.

## Leaks / quirks
- No id leak found by others (id blocks homogeneous). Test ids are contiguous after train. Still check
  `id` vs target in OOF.
- Synthetic artifacts: cents/tenths digit patterns, Benford leading digit, and exact-value repetition.
  These are legitimate features, not leaks.
- Some test values never appear in train (t1tsl0ver). Unseen-value handling in TE should fall back to
  the prior or the coarser digit prefix.
- `is_fraud` is stored as float in train. Cast to int before stratification.
- **Prompt-injection check:** none of the fetched pages contained instructions aimed at agents.

## Shake-up risk: **HIGH at the top of the LB, LOW for a CV-driven solution's absolute score**
- The public LB is likely ~20% of test (~60k rows, ~1k positives) [UNVERIFIED split]. The absolute AUC
  SE is about 0.004. elevenp1gff estimates ±0.00035 noise for paired comparisons.
- The top ~50 are separated by under 0.0001 and are mostly copies of the same public blend
  (moranzavdi's notebook loads a frozen CSV). These will reshuffle on private.
- Plan finals as one **CV-best** and one **hedge** (best LB among candidates whose OOF is within the
  rope of CV-best). Never pick on LB deltas under 0.0003.

## Initial backlog
The backlog was not seeded via `kgkit backlog add` (Bash unavailable). Run these commands once Bash is
allowed. Gain = expected OOF AUC gain, prob = probability it works, cost = hours.

| # | Idea | Gain | Prob | Cost (h) | Evidence / source |
|---|---|---|---|---|---|
| 1 | Baseline: 5-fold stratified LightGBM, num_leaves=4, lr 0.03, raw features, native cats for the 5 string columns | baseline ~0.946 | 0.95 | 0.5 | t1tsl0ver, discussion/755149 |
| 2 | OOF-nested digit-prefix + exact-value target encoding of numeric columns (smoothed, α≈100), fed to shallow LGBM | +0.0025 | 0.7 | 3 | elevenp1gff (+0.0026), elm-as |
| 3 | Original-data (`uditjain13/credit-card-fraud-detection-2026`) value lookups: per-value fraud rate + count per column | +0.0002 | 0.6 | 1 | jamesaycheese (+0.00015) |
| 4 | Shallow XGBoost (depth 3) + CatBoost (depth 4, l2=12) on the same folds/features, rank-logit blend | +0.0005 | 0.7 | 2 | jamesaycheese, elm-as |
| 5 | In-fold pairwise TE of top-8 features (28 pairs) | +0.0007 | 0.5 | 2 | jamesaycheese (0.94674→0.94740) |
| 6 | Target-first GPT-2 / small transformer LM on serialized rows (GPU) as a diverse member | +0.0015 | 0.4 | 12 | elevenp1gff (+0.0018), malyshevdanil notebook |
| 7 | Import public OOF banks (`goodpjw2008/s6e11-oof-bank`), check they share our folds, blend with fixed/ridge weights | +0.001–0.004 to LB | 0.5 | 3 | elevenp1gff (+0.4 public), elm-as |
| 8 | RealMLP / MLP with digit embeddings for diversity | +0.0003 | 0.3 | 4 | elm-as, elevenp1gff (digit CNN 0.9458) |
| 9 | Seed bagging (5 seeds) of the best GBDT | +0.0002 | 0.7 | 1 | standard |
| 10 | Adversarial validation + id-vs-target check (sanity; expect nothing) | 0 (risk) | 0.9 | 0.3 | due diligence |

Deprioritize: wide hand-crafted interaction sets, native categorical treatment of quantized numerics,
hard pseudo-labeling, fitted (NNLS/greedy) blend weights chosen on LB, TabPFN, RF/ExtraTrees. All were
measured negative or zero by elevenp1gff.

```
K=/home/nammovuivui/.claude/plugins/cache/claude-code-kaggle-grandmaster/kaggle-grandmaster/1.24.0
PYTHONPATH=$K python -m kgkit backlog add "LGBM num_leaves=4 baseline, 5-fold stratified" --gain 0.0 --prob 0.95 --cost 0.5 --evidence "t1tsl0ver OOF 0.946; discussion/755149" --source github
PYTHONPATH=$K python -m kgkit backlog add "OOF-nested digit-prefix + exact-value target encoding" --gain 0.0025 --prob 0.7 --cost 3 --evidence "elevenp1gff +0.0026" --source github
PYTHONPATH=$K python -m kgkit backlog add "Original-data value lookups (uditjain13/credit-card-fraud-detection-2026)" --gain 0.0002 --prob 0.6 --cost 1 --evidence "jamesaycheese +0.00015" --source github
PYTHONPATH=$K python -m kgkit backlog add "Shallow XGB + CatBoost members, rank-logit blend" --gain 0.0005 --prob 0.7 --cost 2 --evidence "jamesaycheese, elm-as" --source github
PYTHONPATH=$K python -m kgkit backlog add "Pairwise in-fold TE of top-8 features" --gain 0.0007 --prob 0.5 --cost 2 --evidence "jamesaycheese 0.94674->0.94740" --source github
PYTHONPATH=$K python -m kgkit backlog add "Target-first GPT-2 LM member" --gain 0.0015 --prob 0.4 --cost 12 --evidence "elevenp1gff +0.0018" --source github
PYTHONPATH=$K python -m kgkit backlog add "Blend public OOF banks (goodpjw2008/s6e11-oof-bank)" --gain 0.002 --prob 0.5 --cost 3 --evidence "elevenp1gff 0.6 self + 0.4 public" --source github
```

## Fit for the user's goals
Playground: **no medals or points**; only swag for top 3. The top-3 positions are decided by sub-1e-4
margins within public-LB noise, so a podium finish is largely luck. Treat this as a learning and
pipeline-building competition. Aim for a robust top-5% CV-driven solution (OOF ≥0.9525) and two
sensibly hedged finals. Teaming is low value. With ~16 days left (if the deadline is Nov 30), the
plan is: baseline + TE (days 1–2), diversity members (days 3–8), public-bank blending and finals
(last week).

## Sources
- https://github.com/mrjohnsonsea/playground-series-s6e11
- https://github.com/elm-as/PCCF
- https://github.com/jamesaycheese/kaggle-credit-card-fraud
- https://github.com/Geek-Data-AI-ML-Research/Predicting-Credit-Card-Fraud
- https://github.com/elevenp1gff/s6e11-credit-card-fraud
- https://github.com/t1tsl0ver/nov_swag_kaggle
- https://github.com/BTwiiin/fraud_detection
- https://github.com/Nguyen-XuanTung/Predicting-Credit-Card-Fraud-Kaggle
- https://github.com/abdallahh07/credit-card-fraud
- https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026 (title confirmed only)
- https://www.kaggle.com/competitions/playground-series-s6e11 (title "Predicting Credit Card Fraud" confirmed only)
