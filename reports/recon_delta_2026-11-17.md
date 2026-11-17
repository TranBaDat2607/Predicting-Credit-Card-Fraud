# playground-series-s6e11: delta recon 2026-11-17 (what changed since 2026-11-16)

Scope: only what is new since `reports/recon.md`, `reports/public_work_2026-11-14.md` and
`reports/series_recon_2026-11-16.md`. The Kaggle CLI was authenticated as acc4 (bach7904), which has not joined the
competition. Leaderboard download, kernel listing/pull and dataset listing all worked. `kernels files` on one
notebook (queyrusi) returned 403. Units: 1u = 1e-5 AUC. Numbers are the authors' claims unless marked **(ours)**.
Raw material: `work/logs/delta_*.log`, `work/lb_delta/`, `work/delta_ds/`, pulled notebooks in `ref/`.

## 1. Current leaderboard (public, downloaded 2026-11-17 04:15 UTC)

2,041 teams (+114 since 11-16). **We are rank 342, 0.95303** (team `tranbadat`, 4 submissions on this team row).

| rank | 1 | 2 | 3 | 4 | 5 | 10 | 20 | 50 | 100 | 200 | 300 | 400 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| score | 0.95960 | 0.95837 | 0.95568 | 0.95539 | 0.95504 | 0.95441 | 0.95432 | 0.95427 | 0.95422 | 0.95370 | 0.95330 | 0.95285 | 0.95234 | 0.94915 |
| vs 0.95303 | +657u | +534u | +265u | +236u | +201u | +138u | +129u | +124u | +119u | +67u | +27u | -18u | -69u | |

- Top 5: Smart Manoj 0.95960 (161 submissions), **Dharun MK 0.95837 (new at #2, 64 subs)**, 강북구집돌이 0.95568 (142),
  Ahmet Bugrahan ALTUNOK 0.95539 (21), tine.sh agent 0.95504 (86). High submission counts at #1, #3 and #5 fit
  public-board probing. Nothing public explains them.
- Copy bands: 22 teams at 0.95285, 21 at 0.95422, 20 at 0.95388, 20 at 0.95330, 15 at **0.95430** (goodpjw2008's new
  public file, 1 day old), 13 at 0.95427. The 0.9542-0.9543 band (ranks ~15-110) consists of public ladder files.
- The top public notebook moved from 0.95421/0.95422 to **0.95430** (goodpjw2008 v9). It is still public-board
  fitting, and the author says so: step 12 is -12.4u on replayed OOF, 0/5 folds (section 2).

## 2. New or updated notebooks since 2026-11-16

| notebook | public on record | what it does | OOF on our folds? | honest or LB-fit |
|---|---|---|---|---|
| goodpjw2008/s6e11-lm-ladder-ladder-meets-stack-lb-0-95430 (v8-v9) | 0.95430 | Inference only. Linear "public model" fitted on 99 scored files; steps 10-12 add alexchilton's stack as member 88 plus shares of other authors' steering directions. Its `submission_cv.csv` (v7) = OOF 0.952664 / public 0.95379: weight moved from megayak's LM to the two GPT-2 seeds (+7.3u nested, 4/5) | members yes (87 + replayed stack); file is a weighted blend | **LB-fit** (step 11 -5.7u OOF, step 12 -12.4u OOF, 0/5 folds). The CV file is built on the public-probed 0.95388 base |
| areebbb/s6e11-two-ladders-one-average-lb-0-95428 | 0.95428 | logit-rank average of goodpjw2008's 0.95427 and BhuvanNR's step-10 file | no | LB-fit |
| asteriospanoras/s6e11-lb-0-95428-this-score-is-not-real (v12-v15) | 0.95428 | one more public-model step on Areeb's average; still ships `submission_cv_backed.csv` (0.89 X + 0.11 alexchilton S, +1.5u OOF, 5/5) | replay only | LB-fit (own label), CV-backed alternative included |
| bhuvannr2006/s6e11-fable-two-families-forecast-lb-0-95426 | 0.95427 | same public-model ladder | no | LB-fit |
| malyshevdanil/fraud-signal-lab-gpt-2-and-glm-fusion (11-16) | 0.95424 | mixes frozen frontier files (dataset `s6e11-nov16-afterlab-public-components`: A=asterios v11, G=goodpjw, O=areeb v22, B/S=alexchilton) | no | LB-fit |
| saamhm/eda-blend-lb-0-95239-credit-card-fraud | 0.95424 | blend of public files (title is stale) | no | LB-fit |
| davutkursun/s6e11-what-worked-what-didn-t-lb-0-9526 (V13-V15) | 0.95316 | V13: + amanatar q17 + goodpjw2008 201-member wide stack, nested 0.95253 / public 0.95316. **V14: wide stack mixed in with ONE weight (0.6, chosen by nested CV) instead of being refit inside the stack: nested 0.95259 (+6u, 4/5)**, public 0.95314 | yes (bank in notebook output) | honest |
| sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found (v15-v20) | none on record (author: v2 = 0.95277) | 254 members / 17 sources, logistic stack, nested **0.95255-0.95260**, depending on which yekenot RealMLP loads. The PyTabKit RealMLP (OOF 0.95020) took the largest coefficient (0.266) | yes, partly fold-checked | mostly honest, **but** the loader globs every `oof_*.npy`, so stack-level OOFs (e.g. sometimessubodh `stack_oof.npy`, masayakawamata "public stack v10 outputs") can enter as members. v5 had exactly that leak (author's own diagnosis). Treat 0.9526 as an upper bound |
| sameershaikh27/s6e11-fraud-seed-and-fold-averaging-measured | none | 4-leaf TE LightGBM: 5 seeds +11u OOF / **0u public**; **10 folds instead of 5: +26u** (TE sees 90% of labels); the two add exactly (5 seeds x 10 folds 0.95076); full refit vs fold average rho 0.998 | 5-fold yes, 10-fold no | honest |
| dariushafshar/s6e11-145-oof-pairs-one-stack-lb-0-95246 (v3) | none (author: 0.95246) | 149 pairs / 13 sources, nested 0.952307. Fold-signature test (F >= 10 = aligned). **Its 3 own GPU members (digit-token transformer, from-scratch digit LM, all-cat CatBoost) add -0.5u** | yes | honest |
| georgymamarin/s6e11-fraud-glm-offset-trees-review-budgets | none | H10 shallow trees (public 0.95095), recall at fixed review budget | yes | honest, nothing new for AUC |
| evgendvorkin/s6e11-deep-eda-6-model-blend-oof-0-951014 | (author 0.95146 / 0.95168) | 6-model rank blend (XGB, LGB, Cat, 2 RealMLP, GLM); finding: 84.8% of train rows have an `account_balance_usd` value found in the original data | own only | honest, below our level |
| mathsonchain/s6e11-fraud-what-worked-what-didn-t | 0.95105 | ablation log | own | honest, below our level |
| shivamgravity/pgs-s6e11-{glm-boost, dual/triple-glm-joint-te-boost, ...} (8 notebooks) | 0.9467-0.9480 | GLM-boost with joint TE, Nelder-Mead blend | own | weak |
| muhakabartay/fintfm-starter-playground-series-s6e11 | none | FinTFM (885k-param TFM, context of a few thousand rows, partitioned contexts) | holdout only | weak, no scores published |
| kiza123123/s6e11-exp03x (TabM, ResNet fusion, GPT-2 target-first, CatBoost digit) | 0.9482-0.9486 | personal experiment series | unclear | weak |
| dhananjayk2609/s6e11-fraud-part-3-final-blend-lb-0-953 | none | wide stack / mix, outputs are stack-level OOF | stack-level only | not usable as members |

No new notebook shows a new model family that beats the public pool on OOF. The two new technique notes worth acting
on are davutkursun V14 (anchor a strong stack with one weight instead of refitting it among many members) and
sameershaikh27 (10 folds beat 5 for TE models; seeds do not move the board).

## 3. Discussion forum

`kgkit discussions sync`: still 23 topics, **no new thread since 2026-11-15**. New replies in 759313 (davutkursun
V8-V11, already summarized in the notebook row above). One new point: TabM on the same encodings got weight 0 or 0.007.
RealMLP keeps 0.24 because "it sees each value as a category with its own learned vector". Nothing on leaks, the data
generator or the public/private split. No text addressed to agents/LLMs was found in threads, notebooks or dataset
READMEs. The amanatar vault README is promotional ("Private-LB Shakeup Fortress"), not an instruction.

## 4. Public OOF / prediction datasets (new or not yet pooled)

| dataset | updated | content | folds | in 0023? | worth it? |
|---|---|---|---|---|---|
| **dariushafshar/s6e11-gpu-oof-members** | 11-16 | 3 members (log-odds): digit-token transformer 0.94419, from-scratch target-first digit LM 0.94549, CatBoost all-categorical 0.94659; fixed epochs, no early stop on scored fold; Spearman 0.916/0.935/0.942 to a 149-pair stack | SKF(5,42); `folds_seed42.npy` in golem library | no | low: author measured **-0.5u** on his 149-pair stack |
| dariushafshar/s6e11-golem-oof-library | 11-10 | 9 plain models (LGB/XGB/Cat/HGB/MLP/spline-LR/ExtraTrees), 0.931-0.947; a, h, i early-stop on the scored fold | SKF(5,42), fold file included | no | very low |
| **amanatar/s6e11-sovereign-095423-simplex-and-oof-vault** | 11-16 | 6 "pillar" consensus OOFs (P1 GPT-2 x4 0.95099, P2 tri-TabPFN 0.94968, P3 GP-DVAE+GLM-gen 0.94865, P4 RealMLP/GLM10f/GBN/DCNN/EBM 0.95150, P5 sadam v6 GBDT 0.95112, P6 shallow tree + "KA BPE Markov" 0.95124), "cv_fortress" OOF 0.952562 / public 0.95392, 9 public-frontier test files | SKF(5,42) (stated) | no | pillars are fixed blends of members we mostly hold. "KA BPE Markov" and "DCNN" streams may be new. Blend weights partly public-tuned, so pool only as raw OOFs |
| amanatar/s6e11-sovereign-oof-test-and-orthogonal-vault | 11-11 | newton-cholesky 12-stream, s24 chimera BPE synergy, de-diluted 0.952572, trigen log-odds hybrid; GPT-2 token chunks | SKF(5,42) file included | no | stack-level OOFs (fitted on all folds), so **leaky as members** |
| yekenot/ps-s6-e11-realmlp-pytabkit (notebook output `oof_preds.csv`, re-run 11-16) | 11-16 | RealMLP PyTabKit, OOF 0.95020 per sameershaikh27; largest coefficient (0.266) in his 254 stack | SKF(5,42) per series | **no** (q17 holds the PyTorch one, 0.95002, which we verified) | low-mid: our realmlp study found no unique RealMLP weight, but this is the stronger version and costs 20 min |
| queyrusi/fraud-shared-digit-cnn-weights | 11-05 | digit CNN, 3 seeds x 5 folds, `predictions.npz` / `gen_predictions.npz` | check | no (bank has `realmlp_dig`, not a CNN) | low-mid: different input view; sameershaikh27 says the 0.004 gate had wrongly kept it out |
| sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs | 11-04 | 14 pairs incl. TabPFN 50k and 100k, raw/tuned GBDTs, GLM; v6 pairs are 10-fold | mixed (v6 = 10-fold) | partly (q17: tp3 100k, v6 gb lgb/xgb, v4 cat) | low |
| sk20220623/s6e11-oof-predictions; sometimessubodh/ps6e11-dataset; wguesdon/s6e11-tree-ensemble-predictions; masayakawamata tabpack | 11-09 or earlier | GBDT/MLP experiments (subodh also ships `stack_oof.npy`, a stack, so exclude it) | SKF(5,42) per dariushafshar's fold-signature test | no | very low: same families; dariushafshar's whole 149 pool is 0.95231 < our 0.95240 |
| azizdzhon/bpe-token-fraud-10-fold-oof-and-gpt-2-tokenizer | 11-15 | Cat/LGB/XGB/distil-GPT-2 LM/ResMLP/TabM on **10 folds** | `folds_10.npy` (not ours) | no | not poolable as-is (same issue as sameer_glm10f). Use only if its 10-fold split nests inside ours |
| asteriospanoras/s6e11-public-board-files; malyshevdanil/s6e11-nov16-afterlab-public-components; jamaluddin99 rank blends | 11-15/16 | pinned public **test** files | no OOF | no | LB-fitting material only |

## 5. A finding from our own files (diagnostic, no fitting on the scored fold)

goodpjw2008's published nested OOFs, which we already hold in `data/ext/s6e11-fraud-series-artifacts/`, **beat our
reference stack 0023 on every fold**. Scores are per-fold AUC means (pooled AUC in brackets):

| file | fold mean | delta vs 0023 | folds up |
|---|---|---|---|
| 0023 (ours, nested, ~110 members incl. the two below) | 0.95242 (0.95240) | | |
| `wide_lm_stack_nested` alone | 0.95256 (0.95257) | **+14.4u** | **5/5** |
| `wide_stack_nested` alone | 0.95250 | +8u | |
| q17 `anchor_095370` alone | 0.95255 | +13.0u | 4/5 |
| equal logit-rank average wide_lm + anchor | 0.95257 | +14.7u | 5/5 |
| fixed mixes a*wide_lm + (1-a)*0023, a = 0.25/0.5/0.75 | 0.95248 / 0.95252 / 0.95255 | monotone towards wide_lm | |

Spearman(0023, wide_lm) = 0.9988. **Our logistic refit over ~110 collinear members loses ~14u against the best single
member it was given.** davutkursun saw the same: his wide stack alone was 0.95257, refit among 43 others it scored
0.95253, mixed in with one weight 0.95259. Caveats:
1. goodpjw2008's "nested" OOF may still carry selection bias: member gate and C picked on all folds, magnitude unknown,
   not verifiable from the files (no README).
2. The public board does not confirm it: goodpjw2008 Part 12 (wide stack + 2nd LM) 0.95298 vs our 0023 0.95303.
   Within the ~10u noise of a close pair.
3. The anchor's test file was steered on the public board (expected private cost ~-5u per asteriospanoras).

The number to beat for an honest member or stacker change is therefore **~0.95257 (wide_lm alone)**, not 0.95240.

## 6. Ranked UNTRIED ideas (gain = expected nested-CV gain vs 0023)

| # | idea | evidence | expected gain | P | cost |
|---|---|---|---|---|---|
| 1 | **Anchor-offset stacker**: logit-rank of `wide_lm_stack_nested` as a fixed offset (coef 1), plus an L2 logistic correction on the other members (or a prior-centred L2 that shrinks to "wide_lm only"), C by inner CV. Variant: davutkursun V14, i.e. a stack without the two wide stacks, then mix with wide_lm by one nested-CV weight. Report both vs 0023 and vs wide_lm alone | section 5: wide_lm alone +14u 5/5; davutkursun V14 +6u over in-stack refit; S6E-series practice (few weights > many) | +10..+17u vs 0023; 0..+3u vs wide_lm alone | 0.6 (vs 0023) | 1 h CPU, `src/stack.py --offset` flag |
| 2 | **Re-examine our stacker's loss vs its best member**: stronger C (0.001/0.0003), per-fold vs global logit-rank, dropping near-duplicates (rho > 0.999) before the fit, removing the two wide stacks and the anchor from the member list. 0028 tuned C only on the existing grid and pool | a stack should not score below its own best input; 0028/0029 found the inner AUC flat | part of #1's gain, explains it | 0.5 | 1 h CPU |
| 3 | **Final-pick hedge built from #1**: pick 1 = best nested file among {#1, wide_lm, 0023}; pick 2 = equal logit-rank average of two independently built honest stacks (757897), e.g. #1 + davutkursun's V14-style mix. Never a ladder or 0.9543 file | asteriospanoras: CV-led files expected ~+70u private vs the 0.95417 ladder; S6E10 lesson | robustness, not CV | 0.6 | 0.5 h |
| 4 | **10-fold encoders for our own TE members, used on the test side only** (`train_gbdt.py --te ...` with 10-fold TE / full refit for test predictions; stacker weights still from 5-fold OOF) | sameershaikh27: +26u single model from 10 folds (TE sees 90% labels), seeds 0u public; sameer_glm10f gave +3.6u in 0021 (inconclusive because of folds) | +0..+3u on the stack's test side (CV cannot measure it) | 0.3 | 2-3 h CPU |
| 5 | Pool **yekenot PyTabKit RealMLP** (`kaggle kernels output yekenot/ps-s6-e11-realmlp-pytabkit`; check row order and the fold signature) and **queyrusi digit CNN** (3 seeds; check folds) as two members on top of #1 | PyTabKit took sameershaikh27's largest coefficient (0.266); digit CNN = an input view the bank lacks; but our realmlp study: RealMLP family no unique weight | +0..+3u | 0.25 | 0.5 h |
| 6 | amanatar 11-16 vault: test P6 "shallow tree + KA BPE Markov" and the DCNN stream as raw members (not the pillars, not the fortress) | new names only; most inputs already pooled; weights partly public-tuned | +0..+2u | 0.15 | 0.5 h |
| — | Skip: dariushafshar GPU/golem members (-0.5u measured), FinTFM, more GBDT/MLP banks (sk, subodh, wguesdon, golem), seed bagging (0u public), any 0.9543 ladder file, 10-fold banks (azizdzhon) unless their split nests inside ours | | | | |

Context: no new honest technique since 11-16 moves a stack by more than a few u. The only material lever found is
in our own stacker (#1/#2). The 0.9543 band remains public-board fitting by its authors' own account. #1/#2 at
0.95960/0.95837 are far above every honest number published (+700u above the best honest nested CV).

## 7. Unverified / to confirm
- How goodpjw2008 built `wide_lm_stack_nested` (member gate and C on all folds?), and so how much of the +14u is real.
- `kaggle competitions leaderboard` shows team `tranbadat` at 0.95303 with 4 submissions. Check that this is our team
  (the ledger has more submissions; they may come from another account).
- Rows/fold alignment of the yekenot PyTabKit output and of queyrusi's `predictions.npz` (not downloaded; `kernels
  files` returned 403 for queyrusi's notebook).
- sameershaikh27's 0.9526 may include stack-level OOFs (loader globs every `oof_*.npy`).

## Sources
- `kaggle competitions leaderboard playground-series-s6e11 --download` (2026-11-17 04:15 UTC) → `work/lb_delta/`.
- `kgkit kernels top --sort-by dateRun|scoreDescending|hotness` → `work/logs/delta_kernels_*.log`.
- Pulled with `kgkit kernels pull` (REVIEW.md + notebook in `ref/<slug>/`): goodpjw2008/s6e11-lm-ladder-ladder-meets-stack-lb-0-95430,
  sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found, sameershaikh27/s6e11-fraud-seed-and-fold-averaging-measured,
  dariushafshar/s6e11-145-oof-pairs-one-stack-lb-0-95246, davutkursun/s6e11-what-worked-what-didn-t-lb-0-9526,
  asteriospanoras/s6e11-lb-0-95428-this-score-is-not-real, georgymamarin/s6e11-fraud-glm-offset-trees-review-budgets,
  shivamgravity/pgs-s6e11-triple-glm-joint-te-boost, evgendvorkin/s6e11-deep-eda-6-model-blend-oof-0-951014,
  muhakabartay/fintfm-starter-playground-series-s6e11. None of their code was run.
- `kgkit discussions sync/top/read` (759313, 758700, 759450, 756276, 759246) → `work/logs/delta_disc_*.txt`.
- `kaggle datasets list -s s6e11|...`, `kaggle datasets files`, READMEs/manifests in `work/delta_ds/`.
- Section 5 diagnostic: our `artifacts/0023_stack-pub-all-q17-nosameer/oof.npy` vs `data/ext/s6e11-fraud-series-artifacts/*_nested.npy`
  and the q17 `oof_anchor_095370`, per-fold AUC on `data/folds.csv`.
