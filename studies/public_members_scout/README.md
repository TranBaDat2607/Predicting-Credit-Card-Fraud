# Scout of new public work: does anything add to the two finals? (2026-11-20)

**Question (user).** Has anyone found a way to improve the score since our pool was frozen? If not, mine again for
something the two planned finals (0052, and its hedge 0099 = 50/50 with goodpjw2008's wide_lm) do not cover.

**Answer: yes, one thing.** Three public PyTabKit NN members published 11-17 to 11-19 add **+7.2u** to 0052 (5/5
folds, paired t = 3.5). Choosing the config on the other folds gives +5.6u (5/5). The new stack 0109 is the reference,
and 0110 (the 0099 recipe built on 0109) replaces 0099 as the hedge. Nothing else in the scout survived an honest check.
Units: 1u = 1e-5 AUC.

## Sources scouted

Notebooks run since 11-17 (top by date and votes), new datasets, discussion threads. Pulled into `ref/` and
`data/ext/dl1120/`. Logs are in `work/scout1120/`.

| lead | what it claims | honest check | verdict |
|---|---|---|---|
| board-model notebooks (LB 0.9545-0.9553) | public top | fitted to the public board, by the authors' own account | no private value |
| best honest public stacks | alexchilton 0.95296, megayak 0.95241 public | at or below 0052 (0.95297) | nothing to take |
| wenimohamed zero-fraud zones Z1-Z4 | floor 39-149 "zero-fraud" rows | thresholds re-derived on the training folds (`zero_zone_probe.py`) | **−30.3u** on 0052, −30.7u on 0099; keeping the author's vel cutoffs +0.3u (fold 2: two frauds in the zone, −24.4u) |
| megayak target-first LM update | new LM outputs | identical to the files we already use | nothing new |
| wenimohamed OOF pack (BPE GBDT/GLM, 4) | members | stack gain −0.3u to +0.1u each | ~0 |
| busyaprime own members (52 GBDT/GLM/EBM/NN) | members | all 52: +3.1 ± 1.9u (4/5), single best GBDT −0.2u | below the NN members, not used |
| **PyTabKit NN members** (megayak, yekenot) | members | see below | **+7.2u, kept** |
| queyrusi digit CNN (3 seeds, our folds) | member, an input view the pool lacks | on top of 0109: +0.5 ± 0.5u (4/5). Fold models stop with patience 10 and nothing in the bundle mentions an inner split, so most likely on the scored fold | not used |

## The NN members

| id | member | source | provenance checks |
|---|---|---|---|
| 0106 | RealMLP, 8 seeds, mean of ranks | dataset megayak/s6e11-realmlp-member | our folds (fold F 31 ours, 0.53 on seed 7). `stop_epoch=2` = the last epoch (run_mlp.py read). TE of 2 crosses + hours inside the training rows. A refit test confirms that the validation labels are unused (`studies/tabm_seeds`) |
| 0107 | RealMLP, n_ens 16, 3 epochs | notebook yekenot/ps-s6-e11-realmlp-pytabkit | our folds (F 100 / 0.52). No `stop_epoch`, so pytabkit restores the best epoch on the scored fold. Its log shows the val AUC rising every epoch in all 5 folds, so the restored model is the last epoch. TE inside the training rows. A refit test confirms that keeping the last epoch = `stop_epoch=3` bit for bit (`studies/tabm_seeds`) |
| 0108 | TabM k=8, 1 epoch | notebook yekenot/ps-s6-e11-tabm-pytabkit | our folds (F 347 / 0.52); one epoch, nothing to choose; TE inside the training rows |

Test files: in test order, rank correlation with pool members as high as on OOF (0.984-0.993).

**Probe** (`member_probe.py`): the exact 0052 recipe (C-bag of exact-Newton L2 logistic fits at C ∈ {0.003, 0.01,
0.03, 0.1, 1}, logit-rank z members), warm-started from 0052 with the new column at weight 0. The base refit
reproduces 0052's fold AUCs exactly. Paired DeLong SEs, folds combined. Logs: `work/logs/scout_member_probe{1..5}*.log`,
all configs in `work/scout1120/member_probe.jsonl`.

| added to 0052 | gain | folds up | per fold |
|---|---|---|---|
| megayak RealMLP (0106) | +6.1 ± 2.0u | 5/5 | +9.4 +7.7 +8.5 +2.7 +2.1 |
| yekenot RealMLP (0107) | +4.3 ± 1.4u | 5/5 | |
| yekenot TabM (0108) | +3.4 ± 1.6u | 4/5 | |
| 0106 + 0107 | +6.2 ± 2.2u | 5/5 | |
| **0106 + 0107 + 0108 (= 0109)** | **+7.2 ± 2.5u** | **5/5** | +13.0 +10.8 +6.2 +3.3 +2.6 |
| + 3 more NN (weni RealMLP-BPE v2, weni TabM, busyaprime TabM) | +7.15 ± 3.5u | 5/5 | |
| every new member of batch 1 (10) | +5.8 ± 2.9u | 5/5 | |

**Is the gain real?**

- **Not the leaky wide stacks.** Without goodpjw2008's two wide stacks the same members add more: +7.3u (0106) and
  +8.4u (all three), 5/5 both. With them, adding 0106 *lowers* both wide-stack weights (wide_lm at C = 0.1: 0.42 → 0.36).
- **Selection-aware.** For each fold, the config with the best mean gain on the other four folds (19 probed) scores
  +5.0 +10.8 +6.2 +3.3 +2.6 = **+5.6u, 5/5** (`select_lofo.py`).
- **Another stack split.** With the stack's own outer CV on SKF seed 7 (members keep their OOF): 0106 +5.7 ± 2.0u
  (4/5), all three +7.3 ± 2.5u (5/5).
- **What it is.** Against the 0052 pool, 1.5% of 0106's variance is unique (0107 1.3%, 0108 3.1%). The two RealMLPs'
  unique parts correlate 0.83: runs by two authors, with different seeds and ensembles, leave the same residual, so it
  is signal of the PyTabKit recipe, not run noise. TabM shares 0.4 of it, the digit CNN nothing (−0.02).
  - The pool's best RealMLP (yekenot's earlier PyTorch one, 0.95011 alone) is only 1.2u weaker than 0106 (0.95023).
  - So the gain is in what the recipe adds, not in single-model strength. That is why `studies/realmlp_value`
    (11-16: removing all 11 pool RealMLPs costs 0) did not see it. It could only bound the implementations the pool had.
- **Saturated at three.** 1 member +6.1u, 2 +6.2u, 3 +7.2u, 6 +7.15u. A 4th NN of these recipes is worth ~0, so no
  GPU run for more NN seeds.

**Why it helps** (`why_nn.py`, log `work/logs/why_nn.log`).

- **0052's errors point along the new unique parts.** The log-likelihood gradient of 0052 along each unique part
  (OLS residual on the pool) has z = +5.5 (0106), +3.9 (0107), +4.0 (0108); the digit CNN's is −0.2.
- **The useful part is not a per-value or per-cross effect.** Some of the unique part is a function of single groupings:
  13% of 0106's follows the merchant_category × customer_age cross, 27% of 0108's the exact hours value. But across
  41 groupings (exact values, integer parts, cents, quantile bins, the two target-encoded crosses, each categorical,
  their joint), no group-level part lines up with 0052's errors: in-fold z from −2.6 to +1.1. The rest of the unique
  part keeps z ≈ +5.5 (0106) and +4.2 (0108). So the signal is a smooth function of several features at once: the NN
  inductive bias (PLR-embedded numerics and embeddings in one MLP) that trees, GLMs and LMs do not produce.
- **Diagnostic trap.** Group means of OOF predictions must not pool rows across folds. The members target-encode hours
  and the crosses inside their training folds, so a fold-2 prediction carries the labels of same-valued fold-0 rows.
  Pooling across folds gave z up to +25 for exactly those groupings. The in-fold, leave-one-out version above is clean.
  The stack itself is not affected: each prediction is scored against its own row.

## Result

| record | what | CV | vs | paired | public |
|---|---|---|---|---|---|
| 0109 | 0052 recipe + 0106-0108 | 0.952510 | 0052 | +7.2u, 5/5, t = 3.5 | 0.95309 (0052: 0.95297) |
| 0110 | 50/50 logit-rank 0109 + wide_lm | 0.952573 | 0099 | +4.2u, 5/5, t = 4.0 | **0.95316** (0099: 0.95308) |

- kgkit's own verdict on both is INCONCLUSIVE. That comes from its default ±2e-4 ROPE and a generic seed-noise term
  (P(better) 0.94 and 0.85). Under the no-hard-threshold rule the fold evidence decides.
- Public paired SE for these pairs at n = 60k is 8.5u. Both moved the way CV predicts, but public cannot confirm a 7u
  gain.
- Test rank correlation: 0109 vs 0052 0.99972, 0110 vs 0099 0.99993.
- **What 0109's test file is** (refit in `why_nn.py`, identical to the submitted predictions):
  - L2 logistic regression on all 111 members (0023's 108 + 0106-0108) as logit-rank z-scores, fitted on all 700k OOF
    rows at C = 0.003, 0.01, 0.03, 0.1, 1, applied to the members' test predictions. The five margins are z-scored and
    averaged.
  - 45-59 of the 111 weights are negative at each C: the fit uses contrasts between correlated members.
  - Share of the effective weight: the public s6e11-oof-bank 50% (70 `bank_*` members), other public 31% (32), LMs 9% (4), wide stacks 5% (2),
    the new NN 4% (3).
  - 0106 has the 6th-largest effective weight, 0108 the 23rd. 0107 (rank correlation 0.996 with 0106) is 90th, its
    weight changing sign across C.
- 0110 adds no new fit: it is 0.5 × logit-rank(0109) + 0.5 × logit-rank(wide_lm), and wide_lm is also one of 0109's
  members.

## Closing deep-mining check

`resid_booster.py`: a nested LightGBM residual model on top of 0109's logit. Inputs: the 24 raw columns, label-free
value counts (train + test) for the six high-cardinality floats, the written decimals, and the logit itself.
- Result: **−4.0 ± 1.2u** (2/5 folds); in 4 folds it stops at 1-13 trees.
- In fold 2 it fits 128 trees to its inner slice and loses 19.9u on the held-out fold.
- Nothing is left in the raw view for a shallow booster, the same as the 11-16 check on 0023.

## Decisions

- 0109 keep: the new accepted baseline. 0106-0108 keep as members. 0110 inconclusive: the wide_lm half stays
  uncertifiable on CV, as for 0099.
- Finals plan: **0109 + 0110** (was 0052 + 0099; those are the fallback).
- Backlog #30 done (the PyTabKit half; the CNN half ~0). Backlog #18 note: an own RealMLP is still unneeded, since the
  public PyTabKit members saturate the family.
- No GPU runs: both the NN family (here) and the LM family (`studies/lm_coverage`) are saturated.

## 11-25 follow-up: the public OOF banks posted since 11-23, on 0152

**Sources** (`data/ext/dl1125/`): xiffly/s6e11-eleven-models-oof-0-951227 (11 members: 7 BPE-token XGB plans, an XGB
frequency block, 2 CatBoost token models, a "posterior BPE token" model; 20-fold or SKF seed 20261126, fold F ~1 on our
split), next2060/s6e11-next2060-oof (GLM-boost, GLM-boost with pair keys, RealMLP; our split), bizziberri/s6e11-digit-te-
shallow-trees-oof (GLM, 3-4 leaf LightGBM/XGB, GLM-boost; our split). megayak's 11-23 LM update adds only a fold-0 GPT-2
medium run (its 5-fold file is unchanged).

**Probe:** `member_probe.py` on the exact 0152 refit (`--base-add` its 10 added members, `--ref 0152`, max fold
difference 0.0000u), log `work/logs/scout1125_probe.log`.

| set | stack gain on 0152 |
|---|---|
| next2060 singles (3) | −0.17 to +0.60u (every one within 1 SE) |
| bizziberri singles (6) | −0.13 to +0.41u (bz_xgb2 +0.35 ± 0.17u, 5/5) |
| xiffly singles (11) | −0.11 to +1.60u (xf_10 freq block +1.60 ± 0.93u 5/5, xf_01 +1.32 ± 0.88u, xf_09 +1.28 ± 0.85u) |
| **all 20 together** | **+0.99 ± 1.97u** (4/5) |

- Every new member correlates 0.992-0.999 with a pool member. The xiffly members' unique parts correlate 0.72 with
  one another (reruns of one signal); their gradient z is +2.0 to +3.3, but the best single gain is 1.7 SE, about the
  best of 20 draws of noise.
- OOF-vs-test check: each member's rank correlation with 0152 is 0.001-0.010 higher on test than on OOF, as for the
  members already kept (Storytellers +0.0012, n42 LM +0.0014). Nothing points to an inflated OOF, although the xiffly
  notebook's public 0.95077 sits 4.6e-4 below its claimed CV 0.951227.
- **Decision:** nothing added. Backlog #45 done. The finals 0152 + 0153 stay.

## 11-26 follow-up: the banks posted on 11-25 (kiza123123, adilshamim8), on 0152

**Sources** (`data/ext/dl1126/`): kiza123123's notebooks exp06b-exp11 (17 base members: RealMLP, TabM,
CatBoost/LightGBM/XGB on PV-TE and digit-TE keys, GLM-boost, a joint GLM, a 2-way logistic, a pure FM, DCNv2, a PBLD
RealMLP; all on our split, F 22 to 50,767) and adilshamim8/predicting-credit-card-fraud-101 (GLM, LightGBM on the GLM
residual, XGB, CatBoost, an encoding bag, a chain; its fold file equals ours). The notebooks' own blends were left out.

**Probe:** the 11-25 command on the exact 0152 refit (max fold difference 0.0000u): `scout1126.sh`, log
`work/logs/scout1126_probe.log`.

| set | stack gain on 0152 |
|---|---|
| kiza123123 singles (17) | -0.92 to +0.65u (DCNv2 +0.65 +/- 0.80u, 4/5) |
| adilshamim8 singles (6) | -0.37 to +0.58u (GLM +0.58 +/- 0.42u, 4/5) |
| **all 23 together** | **-3.26 +/- 2.50u** (2/5) |

- The three families the pool lacked have the largest unique shares (2-way logistic 0.118, FM 0.093, DCNv2 0.054) and
  add -0.17, -0.34 and +0.65u.
- Gradient z reaches +2.8 (PBLD RealMLP, XGB GLM-boost) with stack gains of +0.23 and -0.68u: as on 11-25, a gradient z
  says little about the refit.
- **Decision:** nothing added. The finals 0152 + 0153 stay.

- **Public top on 11-26 (0.9569-0.9572):** six inference-only notebooks (daoviet, areebbb, monya1, mzishran,
  dennis6886, sirrajnish) chain each other on goodpjw2008's "board model" (LB 0.95687). By its own account, it is a
  model of the public board fitted on 244 scored files; each step is chosen by its forecast of the public score. On
  top come rank extrapolation between two scored files and the same four zero-fraud zones as above (Z1 mrs < 13.1,
  Z2 vel <= 4.1 & mrs <= 20, Z3/Z4 clean rectangles). Those zones were tested on 11-20: -30.3u when the cutoffs are
  re-derived on the training folds, +0.3u with the authors' cutoffs. No private value, nothing to take.

## Rerun

```sh
D=data/ext/dl1120   # downloads: kaggle datasets download megayak/s6e11-realmlp-member; kaggle kernels output yekenot/ps-s6-e11-{realmlp,tabm}-pytabkit
python studies/public_members_scout/member_probe.py mega_realmlp=$D/megayak-realmlp-member/mlp_oof.npy \
  yek_realmlp_ptk=$D/yekenot-realmlp-pytabkit/oof_preds.csv:is_fraud yek_tabm_ptk=$D/yekenot-tabm-pytabkit/oof_preds.csv:is_fraud \
  'set:mega+yek+tabm=mega_realmlp,yek_realmlp_ptk,yek_tabm_ptk' --weights ser_wide_lm_stack,ser_wide_stack   # + --drop ser_wide_lm_stack,ser_wide_stack, --outer-seed7
python studies/public_members_scout/select_lofo.py
python studies/lm_generator/stack_plus.py --name stack_0052_nn3 --add 0106_pub-megayak-realmlp8 --add 0107_pub-yekenot-realmlp-ptk --add 0108_pub-yekenot-tabm-ptk
python studies/public_members_scout/resid_booster.py --base 0109_stack-0052-nn3
python studies/public_members_scout/zero_zone_probe.py
# 11-25 follow-up on 0152 (A=artifacts, X/N/B = the three banks under data/ext/dl1125/):
python studies/public_members_scout/member_probe.py m106=$A/0106_pub-megayak-realmlp8/oof.npy ... m148=$A/0148_anyw-tf-d42/oof.npy \
  n2060_glmboost=$N/oof.csv:glmboost ... bz_glm=$B/oof.csv:glm ... xf_01_xgb_token_plan_v0=$X/01_xgb_token_plan_v0/predictions.npz:oof_margin ... \
  --base-add m106,m107,m108,m133,m134,m136,m103,m146,m147,m148 --ref 0152_stack-0135-lm5 --grad --group
```

## 11-30 last recon: sametsssx's 58 own members, avazaku's support distance, the 0.95799 public top

**Sources:** forum 762591 (sametsssx "Honest stack of 300+ public OOFs", 11-28) and its dataset
`sametsssx/s6e11-own-oof-members` (58 OOF/test pairs, `folds.npy` equal to ours row for row; under `data/ext/sametsssx/`);
notebook avazaku/s6e11-distance-to-fraud-support (11-27); the public top 0.95799 (areebbb, mzishran, kalidenaiarys,
rishabhbafnaiiitd, dennis6886): inference-only rank shifts and "AG continuation" extrapolations along goodpjw2008's
board-model steps. That is a fit to the public board with no private value, and nothing was taken from it. The 11-30
write-up (762986) reports nothing past the wide LM stack.

**Support distance** (`support_distance_probe.py`, log `work/logs/support_distance_probe.log`): a soft version of the
zero-fraud zones. The row's logit is lowered by gate * tanh(d / 5), where d is the distance below the lowest fraud
merchant_risk_score (also per velocity cutoff, and for clean rows). The frontier is re-derived on the training folds and
the gate is on the rank quantile: the notebook reads a uniform-rank leader file. On 0152 the notebook's settings give
**+0.99 +/- 1.13u, 4/5**; fold 2 loses 3.4u because 3 of its frauds lie inside the "support". It is noise, as the hard
zones were.

**sametsssx members** (`scout1130.sh` on the exact 0152 refit, log `work/logs/scout1130_probe.log`; `scout1130_s7.sh` on
the outer seed-7 split, log `work/logs/scout1130_s7.log`):

| set | our folds | outer seed 7 |
|---|---|---|
| all 58 | +8.41 +/- 3.30u, 5/5 | - |
| **clean 50** (no distill / pseudo-label / stack, fixed by name before the run) | **+3.84 +/- 2.36u, 5/5** | **+4.64 +/- 2.45u, 4/5** |
| clean 50 + distill_all_families | - | +8.49 +/- 2.69u, 5/5 |
| singles | -0.64 to +3.51u (distill_all_families +3.51, xgb_pseudo_distill +2.42, distill_lgb_xgb +2.35, nn_resnet_token_te +1.94) | |

- `10f_{lgb,xgb,cat}_pl_v3` have fold signature F 0.5-2.9: built on another split, so they leak through the stack
  (the standing gotcha). They are left out.
- Distill students: the dataset gives no recipe. A student fitted on same-split teacher OOF learns held-out labels
  through the teacher's training rows. Their test-vs-OOF rank correlation with 0152 (+0.0019/+0.0030) looks like their
  siblings' (+0.0015 to +0.0042), but that check cannot rule out such a leak. They are left out.
- **0216** = 0152 + the clean 50 (ledger 0166-0215, `keep --member`): CV **0.952644** vs 0.952613, +3.8u 5/5, fold t
  7.6, z 0.68 with seed noise, P(better) 0.75. **0217** = the 0153 hedge recipe on 0216: CV 0.95268, +2.7u vs 0153 5/5,
  z 0.59. Both are inconclusive. Public: 0216 0.95319 (-4u vs 0152), 0217 0.95327 (-1u vs 0153), both within noise; CV + public
  combined +1.4 +/- 4.0u (P 0.64) and +0.7 +/- 2.9u (P 0.60). The finals are the user's call.
- **Four more outer splits** (`scout1130_seeds.sh <seed>`, `member_probe.py --outer-seed N`, logs
  `work/logs/scout1130_seed*.log`): the clean 50 on 0152 gain +4.13u (seed 11, 5/5), +5.21u (2024, 4/5), +6.00u (31337,
  4/5) and +4.35u (99, 4/5). Over six stack splits the gain is +3.8 to +6.0u, mean +4.7u, every one positive. The gain
  does not depend on the stacker's split. It does not cover the members' own seed noise.

```sh
bash studies/public_members_scout/scout1130.sh; bash studies/public_members_scout/scout1130_s7.sh
python studies/public_members_scout/support_distance_probe.py
python studies/lm_generator/stack_plus.py --name stack_0152_sm50 <0152's ten --add> --add 0166_pub-sm-... (0166-0215) --parent 0152_stack-0135-lm5
python src/avg_blend.py --name hedge_0216_widelm --members 0216_stack-0152-sm50 ser:wide_lm_stack --parent 0153_hedge-0152-widelm
```
- **Validation audit of 0216/0217** (validation-auditor, 11-30; scripts `audit_1130/a1-a6.py`, logs
  `work/logs/audit_1130/`): **no leak**. Member files equal the source bit for bit. The 10f members are nested in our
  split (F ~26 on SKF(10, 42), 0.4-2.4 on other seeds). The base-margin members show no self-label signature (gradient z
  <= +0.57), and the gradient z over the 50 has no outliers. 0216 is reproduced exactly (OOF and test to 1e-13), the
  CSVs equal expit(test), and 0217 is the 0153 recipe exactly. The C grid is fixed. **But the gain is optimistic:**
  without the 5 members tuned or feature-selected on all folds the gain is +2.2u; without all 17 flagged members
  (tuned/selected, TE trio, orig four, tabm, base-margin/10f four) it is +0.8u. One scored-fold-ES member is worth about
  +0.7u here (0026 vs 0117). The honest gain is about +1 to +3u, inside the paired SE of ~4u. The outer splits re-split
  only the stacker, so they are not independent evidence. Members to drop: none (pruning now would be another selection).

