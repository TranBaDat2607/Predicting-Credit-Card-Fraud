# Playground Series prior art — what won S5E6–S6E10, and what we have not tried

Date 2026-11-16. Source: winning-solution threads of 22 past episodes (`kgkit discussions solutions` per episode; index
in `work/recon_series/solutions_index.txt`). I read the first posts of 30 top write-ups in full (raw text in
`work/recon_series/`, not committed). All numbers are the authors' own claims. Units: 1u = 1e-5 AUC.

## 1. What wins Playground now (S6E3–S6E10, the AUC and log-loss episodes)

The episodes split into two eras:

- **S5 to S6E2: heavy feature engineering plus a wide stack.** The levers were digits and decimals, exact-value TE,
  snap-to-original features, the original data as rows or as stats, and 100–850 diverse OOFs combined with a ridge or
  logistic stack. Our pipeline already covers this era (value TE, digit keys, GLM-boost, a 99+ member logistic stack).
- **S6E8 to S6E10: members that model the generator.** The winners in this era all had a model family that the
  public banks did not:

| Episode | Winner's edge | Size of the edge |
|---|---|---|
| S6E10 1st (Deotte) | Target-first GPT-2 ("Storyteller", P(x\|y) with Bayes); Q-FT transformers | single model = the 245-member public stack; +37u, then +39u more from extra GPT-2s |
| S6E10 4th | AO-ARM from scratch, pretrained on train+test+original, 32 orders | ~70% of the stack's weight; alone it was top-10 |
| S6E10 7th | GenPure: generative transformer, 36 epochs, many seeds bagged; **TabPFN-3.5 got the largest single coefficient** | longer training +160u per seed |
| S6E10 9th | Column-token transformer, **self-supervised pretraining on train+test (masked-token + RTD) for 240–2000 epochs**, then a 3–4 epoch fine-tune | best single 0.96161 |
| S6E10 11th | Q-FT (ModernBERT, RTD pretraining) added to a 300-model stack | +28u OOF, +19u private (the largest step) |
| S6E9 2nd | **TabPFN-3.5 with the full labelled context** (428k rows, no subsampling), inputs = raw + GPT-2 BPE tokens + LLR columns + label-free group columns | most valuable member (−2.4u if dropped); +18.6u per doubling of the context, not saturated |
| S6E9 3rd / 13th / 20th | **GPT-2 BPE token keys of the numeric strings** (TE on the 1st token, the first 2 tokens, the last token) + generator-aware ridge LR on the token hierarchy + residual GBDTs from the GLR logit | "largest single gain of the last week": +20–35u per model, every family |
| S6E8 1st/14th | 556 verified streams; Lookup-Transformer the best own single model | |

Practices that recur in every top write-up of S6E5–S6E10:
- Nested CV for every decision; public LB ignored. In the S6E9 2nd-place data, public-tilted files lost 0.88u of
  private per 1u of public gained.
- A plain L2 logistic stack on standardized logits. Re-tuning C as the pool grows was worth +3u (S6E10 29th).
  sklearn's default tol stops early on collinear logits, which cost 0.35u (S6E9 13th; they used damped Newton).
- Fixed epochs for NNs (no early stopping on the scored fold).

## 2. Checked against our ledger

| Technique | Status here | Notes |
|---|---|---|
| Value / digit TE, GLM-boost, shallow trees | done (0004, 0008) | |
| Target-first LM | done (own seed 11, 0016/0017: −2.2u in the stack) | the banks hold 5 LMs |
| AO-ARM pretrained on train+test | done (0018/0019: +2.3u, within ROPE) | |
| Masked reconstruction, masked MLP | done (0010–0015) | |
| RealMLP / TabM / spline GLM | pooled (0020–0025); no unique weight | |
| Original data rows / lookups / row copies | done, ~0 | |
| **TabPFN-3.5 at full context with engineered inputs** | **not tried by us** | the public TabPFN in the pools is the starter (0.94901), probably subsampled on raw features |
| **GPT-2 BPE token keys of numeric strings** | **not tried** | our digit keys are decimal; BPE splits at other places (S6E9: decimal bins +0u, BPE keys +35u on the same base) |
| **Discriminative column-token transformer with RTD pretraining (Q-FT style)** | **not tried** | our transformers are generative (LM, AO-ARM) |
| **Soft pseudo-labels on test** | not tried | |
| **Multi-split bagging of own members (the 1/k rule)** | not tried | A(k) ≈ A∞ − 21u/k (S6E9 13th) |
| AUC-direct level-3 blend | not tried | +1.6u (S6E9 2nd) |
| Stacker C re-tune + convergence check | partial (C by inner CV) | cheap |
| ID-ordered drift (S5E12 2nd: train tail ≈ test) | global check only (AUC(id) 0.4985) | a rolling check is cheap; low prior |

## 3. Recommendations, ranked (gain = expected nested-CV gain on top of 0023)

| # | Idea | Gain | Prob | Cost | Why |
|---|---|---|---|---|---|
| 1 | **GPT-2 BPE token keys** for amount_usd, hours_since_last_txn, distance_from_home_km, account_balance_usd, velocity_score, merchant_risk_score: TE on the 1st token, the first 2 tokens and the last token+count; counts over train+test. Add as one flag to `train_gbdt.py` (on 0008), then check the stack. | +2–10u stack | 0.35 | 2 h CPU | Biggest late lever in S6E9 for every family. It is a cheap test of whether the generator wrote numbers as BPE tokens. Risk: the LMs already hold it, as with masking (0010). |
| 2 | **TabPFN-3.5, full or near-full context**, inputs = raw + value TE + digit/BPE keys + our LM/AO-ARM LLR columns. | +5–25u | 0.3 | 10–30 GPU-h | The most valuable member in S6E9 2nd and the largest weight in S6E10 7th. Our fold-train is 560k rows, which may not fit a T4 even with an int8 KV cache. Fallback: all ~9.4k positives + 200–300k negatives (rank-invariant), averaged over 2–3 negative draws. Screen on fold 0 first. |
| 3 | **Column-token transformer, RTD + masked pretraining on train+test (200+ epochs), short fine-tune, fixed epochs** (S6E10 9th / Q-FT v2). | +3–20u | 0.25 | 15–40 GPU-h | A discriminative transformer that the banks do not hold. S6E10 11th: the largest single step to a 300-model stack. We have 179 GPU-h left across the accounts; GPU accounts D–G have 30 h each. |
| 4 | **Multi-split bagging** of our best own members (0008 GLM-boost; the BPE variant if #1 passes) over fold seeds 7/11/13, averaged in one stack column. | +1–5u | 0.4 | 3 h CPU | Variance reduction is the one rung that held on both boards ("second LM seed"). |
| 5 | Stacker hygiene: damped-Newton or newton-cholesky convergence check; re-tune C on the current pool; AUC-direct final blend. | +0.5–3u | 0.5 | 1 h | Cheap; also makes the finals more robust. |
| 6 | Soft pseudo-labels: test rows with fold-safe soft labels from our own members only (public members' test files saw every fold). | +0–5u | 0.2 | 3 h | It worked in S6E9 3rd and S5E10, but needs a fold-k-free teacher, which rules out the bank. |

Do not: tilt toward public scores (S6E9: −0.88u private per 1u public), add more GBDT/RealMLP variants on the same
features (0020–0025), or chase the top 3 (0.0028 above any honest stack).

**Result of #1 (same day):** 0026 = 0008 + `--te bpe`: CV 0.95081, +0.00054 vs 0008 (5/5 folds, t=7.7). Below 1000,
GPT-2 splits a number exactly at our int/decimal digit keys, so the new keys are the first tokens of amount and
balance plus a last-token (decimal-suffix) key for each continuous column. In the stack (0027 = 0023 + 0026) the
gain shrinks to +7.9e-06 (t=0.95): inconclusive, since the LMs and the bank already hold the token signal. Not
submitted.

**Suggested order:** #1 and #5 today on CPU (fast and cheap). In parallel, a fold-0 TabPFN context screen (#2) on a
30 h account. Start #3 only if #2's screen is flat, since both compete for the same GPU week. The quota resets
2026-11-21, so the last full quota runs 11-21 to 11-28.
