# Public work review — 2026-11-14 (code tab, discussion tab, leaderboard)

Sources: `kgkit discussions sync/top/read` (21 topics), `kgkit kernels top` (by score, votes, hotness), 8 notebooks
pulled to `work/kernels/` with `kgkit kernels pull`, `kgkit standing` (public LB, 14 Nov 13:54 UTC).
All numbers below are other people's claims unless marked "ours".

## 1. The leaderboard

1,785 teams. Public scores at rank:

| rank | 1 | 2 | 3 | 4 | 5 | 10 | 20 | 50 | 100 | 200 | 300 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| score | **0.95784** | **0.95604** | **0.95568** | 0.95442 | 0.95437 | 0.95400 | 0.95390 | 0.95388 | 0.95370 | 0.95340 | 0.95291 | 0.95180 | 0.94771 |

- **Most of the top is copies of public notebooks.** 47 teams sit at exactly 0.95388 (Areeb Ali's public notebook),
  21 at 0.95330 (Strike 9), 16 at 0.95370, 14 each at 0.95354 / 0.95347 / 0.95300. 94 teams are at or above 0.9538.
- **The top 3 are far outside that band**: +0.0039, +0.0021 and +0.0018 above 0.9539. asteriospanoras measured the
  public-gap noise between two *different* strong files (rank correlation 0.987) and found #1 "many SDs above the
  band". So either they have a real new signal, or they fit the public labels (probing). Nothing public explains it.
- Our accepted baseline (0003, CV 0.94770) equals rank ~1000 today.

## 2. What the public top files are

- **Public LB 0.9533–0.9539 = "ladders"** (amanatar, Moran Z, goodpjw2008, Areeb Ali). They start from "Strike 9/10"
  files that publish **no OOF**. They then add small logit/probit-rank steps toward ~87 public members, keeping a step
  when the public score rises. The latest 0.95390 uses a "2nd-order curved ladder" in probit-rank space.
- These are **inference-only** notebooks: they load frozen CSVs and train nothing.
- asteriospanoras replayed every rung on a nested OOF. Results:
  - Most 1–2 point public rungs are flat or negative on OOF.
  - Only two kinds of step hold up: a second seed of the same LM (+1.9e-5, 5/5 folds), and goodpjw2008's "bold mix" (+14 to +23e-5 nested).
  - Keeping the best of 8 probes has an expected private value of about −3 points.
  - On OOF, the honest wide LM stack is still *ahead* of the 0.95388 file's OOF counterpart.
- yashteotia simulated public probing on OOF: +0.00027 public / −0.00010 private, on average over 60 runs (discussion 757897).

## 3. Honest (CV-backed) numbers — what is actually achievable

| pipeline | CV | public |
|---|---|---|
| logistic regression, raw | 0.94187 (**ours 0.94187**) | |
| LightGBM 4 leaves | 0.94771 (**ours 0.94770**) | |
| + per-value TE, nested | 0.94884 (+0.00113) | |
| + digit keys (int part, int/10, tenths, cents, leading digits) | 0.95031 (+0.00147) | |
| + seed-bagged encodings (3 seeds) | 0.95051 (+0.00019) | |
| + GLM-boost (4-leaf trees starting from a logistic regression's logit) | 0.95106 (+0.00056) | 0.95110 |
| best single XGBoost, digit + exact TE (evgendvorkin) | 0.95028 | 0.95101 |
| RealMLP (yekenot) | | 0.95119 |
| target-first GPT-2 alone (elevenp1gff) | 0.9493 | |
| logistic stack of all public OOF banks (278 models), nested | **0.95261** | 0.95306 |
| average of two independently built wide stacks | 0.95262 | 0.95306 |

The ladder table is discussion 755149. It is scored on StratifiedKFold(5, shuffle=True, random_state=42), the
same recipe as our `data/folds.csv`. Our logistic regression and 4-leaf baseline reproduce its first two steps to the
5th decimal, so our folds almost certainly match the public OOF banks row for row. Verify with the bank's fold column
before blending.

- **Self-trained ceiling ≈ 0.9511 CV. Pooled with public OOF banks ≈ 0.9526 nested CV ≈ 0.9531 public.**
  Public ladders add 0.0007–0.0008 on top of that, and nested CV confirms only a fraction of it.
- Combiners measured on nested CV (asteriospanoras):
  - Hill climbing on a bank that already contains the stack: 0.
  - Logistic regression on ~80 deduplicated members, C by inner CV: −28e-5 vs a plain logistic stack.
  - Weights proportional to pairwise AUC: −41e-5.
  - A nonlinear meta-model: −39 to −56e-5.
  - Only new information kept gaining (another seed, another view of a strong model), never cleverer weights.

## 4. Techniques the community agrees on

1. **Shallow trees** (3–4 leaves, depth 2–3). The labels are close to a logistic formula: a logistic regression fitted
   on the 20k original rows scores 0.934 on train. Inside the original data, logistic regression beats LightGBM (0.945 vs 0.921).
2. **Nested digit-key + per-value TE** is the largest single lever (+0.0026 combined). Leaky TE "scores" 0.981 on fold 0.
3. **GLM-boost**: fit logistic regression with solver="newton-cholesky" (lbfgs stops early, at 34 iterations) on TE logits, then
   LightGBM with `init_score` = GLM logit. 13 pair keys help the GLM (+0.00035) but barely help the boosted model.
4. **Target-first LMs** (GPT-2 / compact LM over serialized rows, label token first): the most diverse member. Every
   top ladder holds 2–3 of them (megayak, masayakawamata, goodpjw2008 seed 7 / seed 2026).
5. Others in the pools: GP + DVAE (daoviet), digit-sequence CNN (queyrusi, Sameer Shaikh), RealMLP, TabPFN-3.5.
   TabPFN and extra GBDT files "lose a point" in the ladders.
6. XGBoost on the same features matches the LightGBM bag (rank correlation 0.997) and adds nothing to the blend.
7. Small synthetic fingerprints (evgendvorkin):
   - `hours_since_last_txn` ending .03: odds ratio 1.73, held out on half of train.
   - `amount_usd` ending .49: odds ratio 1.32.
   - `merchant_risk_score` is non-monotone: 70–80 has 15.5% fraud, 80–90 has 4.1%.
   - Original account balances are reused unevenly (one value appears 974 times), with a weak label echo (2.09% vs 1.67%).
   - The `distance_from_home_km` tail above 58 km was dropped.
   - Profile features (group means and deviations) gave only +0.00017.
8. Honest-CV hygiene (asteriospanoras): early stopping on the scored fold inflates each member by +2–3e-5. Stack
   weights fitted on the full OOF and reported on it read high: refit fold by fold.

## 5. What this means for us

- **Our pipeline is behind but on the right road.** 0.94770 → ~0.9511 self-trained is a known path (backlog #1, #13,
  #12, #14). The value-TE screen from our EDA (+0.0021) already reproduces most of steps 3–4.
- **Pooling the public OOF banks is legitimate and large** (+0.0015 over the best self-trained model, to 0.9526 nested). It requires:
  - same folds (they appear to be ours);
  - a plain logistic stack on logit-ranks, refit inside the outer folds;
  - downloading the banks (goodpjw2008/s6e11-oof-bank, mathsonchain 17 singles, masayakawamata GPT-2 OOF, megayak LM, sadamtorres TabPFN pairs, …).

  It is also what 300+ teams do, so it lands us *in* the crowd, not above it.
- **Getting above the crowd needs members the banks lack.** Every bank member is public, so its information is
  already in every stack. Candidates:
  - our own target-first LM run with more seeds or a larger model (246 GPU h available; a second seed is the one rung that held up everywhere);
  - a class-conditional generative model (the s6e10 lesson);
  - a GAM/spline GLM-boost tuned on our digit keys.
- **Top 3 on the private LB**: the public #1–#3 are 0.002–0.004 above the band. If that is real signal, nothing in the
  public record matches it, and the honest stack is ~0.0013 below #1 even before the ladders. If it is public-label fitting, it falls back on private.
  - A realistic honest goal: a nested CV of 0.9527+ with a member the crowd lacks. That puts us at the top of the
    honest band, which is where private top-10s usually come from after a shake-up.
  - Do not ladder on the public LB: the measured expected private value of a kept public probe is negative.

## 6. Leak check behind the top-3 gap (ours, `work/probe_leak_overlap.py`)
- Test rows identical to a train row: 0. Identical to an original row: 0.
- Test rows matching a train row on all 6 continuous values: 0 (original: 0). On 4: 0 (original: 0).
- On only 3 (amount, hours, distance): 75 of 299,984 (original: 1). That is chance level for 3 columns.
- No two train rows share their 4 high-cardinality continuous values.
- So no row-copy or near-duplicate leak exists between test and train or the original. The public #1–#3 gap does not
  come from a lookup we can reproduce. It is either a genuinely better model or fitting to the public labels.
