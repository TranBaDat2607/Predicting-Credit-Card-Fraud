# How the solution developed

It started on 2026-11-14 with a 4-leaf LightGBM at CV 0.94770 (0003). It ended on 2026-11-30 with two finals: the
plain stack 0152 (private **0.94962**, rank 41 / 3,769) and a hedge 0217 (private 0.94917). Three things made the
difference:

- **pooling the public OOF banks**, which share our split, under a strict provenance check: +0.0027 in CV (0004 → 0007), by far
  the largest step;
- **adding members the pool lacked:** public PyTabKit NNs, GPT-2 Storytellers, and our own GPT-2-family generator
  members, about +0.0002 in CV;
- **keeping one final without the leaky wide_lm hedge.** Every hedge lost 0.0004-0.0005 on private.

The final pipeline alone is in [`../solution/`](../solution/README.md); every experiment, with its command and code, is
in [experiments.md](experiments.md). Unit: 1u = 1e-5 AUC.

![Private score of the 19 submissions over time. The plain stacks rise from 0.94914 (0007) to 0.94966 (0216), and every wide_lm hedge sits 0.0004-0.0005 below its parent](../docs/figures/private_over_time.png)

## The map

The lineage graph is at the top of [experiments.md](experiments.md#lineage).

| Phase | Question | Answer | Reference after | Records |
|---|---|---|---|---:|
| [1-2. Baselines and value encodings](#1-baselines-and-value-encodings-11-14) | What does a single model reach? | Shallow trees + nested value/digit TE: 0.94965 | 0004 | 5 |
| [3. Stacking public OOF banks](#3-stacking-public-oof-banks-11-14--11-15) | Can other people's OOFs be pooled honestly? | Yes, they share our split: 0.95233 | 0007 | 6 |
| [4-5. MLP masking, AO-ARM](#4-5-own-members-on-the-same-features-11-15) | Does an own NN or generative model add to the pool? | No: within ±3u | 0007 | 8 |
| [6-7. New banks, input audit](#6-7-new-banks-and-the-stack-input-audit-11-16--11-17) | Which public members are honest? | q17 adds +6.4u; the wide stacks are leaky | 0023 | 19 |
| [8. Deep mining](#8-deep-mining-11-18) | Is there signal the pool misses? | None within ±5u; the generator is tempered GReaT | 0023 | 9 |
| [9. Stacking strategies](#9-stacking-strategies-11-18) | Is the combiner the bottleneck? | No: the C-bag gives +1.2u; other "gains" are wide_lm weight | 0052 | 52 |
| [10. Own generator LMs on T4](#10-own-generator-lms-on-kaggle-t4-11-19--11-20) | Does an own target-first LM add? | +1u, noise; the LM channel saturates at 4 LMs | 0052 | 6 |
| [11. Public PyTabKit NNs](#11-public-pytabkit-nn-members-11-20--11-21) | Do the newer public NNs add? | Yes: +7.2u, 5/5 | 0109 | 11 |
| [12. Endgame six](#12-endgame-six-11-21) | Do the six open ideas move 0109? | No; distillation leaked (+136u fake) | 0109 | 16 |
| [13. GPT-2 Storyteller](#13-public-gpt-2-storyteller-members-11-23) | Do the public Storytellers add? | +4.8u, 4/5 | 0135 | 3 |
| [14. LM family](#14-the-lm-family-replica-detective-anywhere-11-24--11-26) | Do the generator readings the pool lacks add? | Together +6.0u, 4/5 | **0152** | 30 |
| [15. Last recon and finals](#15-last-recon-and-the-finals-11-30) | Does a new public bank add? | +3.8u (honest ~1-3u) | 0216 | 52 |

## 1-2. Baselines and value encodings (11-14)

**The question.** How far does one model go on 700k synthetic rows with 24 features and 1.67% fraud?

| Record | Change | CV | Δ vs parent | Decision |
|---|---|---:|---:|---|
| 0001 | LightGBM, raw features | 0.94646 | | baseline |
| 0002 | logistic regression | 0.94187 | | kept as a reference |
| 0003 | 4 leaves | 0.94770 | +0.00124 (5/5, t 22) | baseline |
| 0004 | + nested exact/digit value TE (`--te exact,digit`) | 0.94965 | +0.00196 (5/5, t 4.6) | keep |

The signal is nearly additive: a depth-1 GAM comes within 0.0003-0.0006 of 4 leaves
([studies/eda_deep](../studies/eda_deep/README.md)). The lever is the *value*: exact values and their digits repeat,
each with its own fraud rate. The encodings are cross-fitted inside each training fold. Adversarial AUC is 0.4985, so
test is drawn like train. The frozen split is `StratifiedKFold(5, shuffle, seed 42)`.

**What I took from it.** On a GReaT-generated table, the values and their written form carry the signal, not the
interactions.

## 3. Stacking public OOF banks (11-14 – 11-15)

**The question.** The public honest ladder reached ~0.9511 for single models and ~0.9526 for stacks. Our own
0001-0004 reproduced its first steps exactly. Were the public banks on our folds?

They were: we checked row for row. `src/stack.py` is a nested logistic stack on logit ranks.
- **0006:** 42 members, 0.95203.
- **0007:** 99 members, including goodpjw2008's nested wide stacks, 0.95233 (+0.00030), public 0.95292.

From here on, the stack is the model, and every idea is judged by what it adds to the stack.

**Dead ends.**
- **0008, GLM-boost:** our best single model (0.95026, +0.00061) adds +0.7u to the stack (0009). The banks already
  hold it.
- **0016, our own target-first LM seed:** -2.2u (0017). Our T4 runs in fp16 were 150-230u below megayak's run of the
  same code.

## 4-5. Own members on the same features (11-15)

**The question.** Does an MLP with masking augmentation, or a from-scratch any-order generative transformer (AO-ARM,
pretrained on train+test), see what the pool misses?

- **MLP:** 0012 scores 0.94904, better than every public RealMLP, yet adds -0.3u to the stack (0014).
- **Masking:** 0013 masks inputs during training. Spearman 0.996 with 0012: discard
  ([studies/masking](../studies/masking/README.md)).
- **AO-ARM:** 0018 scores 0.94407 alone and adds +2.3u, 4/5, P(equivalent) 1.00
  ([studies/aoarm](../studies/aoarm/README.md)). Its validation curve peaks at epochs 8-12 and then overfits.
- **Copied original rows:** synthetic rows copy no original value pairs; pair co-occurrence matches chance
  ([studies/row_copy](../studies/row_copy/README.md)).

**What I took from it.** A strong single model is not a useful member. The pool already holds what models trained on
the same features can learn.

## 6-7. New banks and the stack input audit (11-16 – 11-17)

**The question.** New public banks appeared: alexchilton (38 members) and amanatar's q17 bundle (16 streams). Which of
them are honest on our split?

- **0020 (+alexchilton): -0.5u.** Its GBDT and TabM members early-stop on the scored fold.
- **0021 (+q17): +10.7u**, but +3.6u of it is `q17_sameer_glm10f`, built on a 10-fold split. **0023** drops it:
  0.95240, +6.4u vs 0007 (4/5, z 2.15). It became the reference stack and the pool every later stack builds on.
- **The audit (#26).** goodpjw2008's two wide stacks, members of 0023 at ~0.44 weight each, are built on inputs we had
  excluded as leaky:
  - alexchilton's members, early-stopped on the scored fold;
  - sameershaikh27's 10-fold members;
  - stack-level OOFs.

  wide_lm alone scores 0.95257, above our whole stack. 0034 (0023 without both wide stacks) scored -6.1u in CV and
  -38u on public. I read the public loss as "the wide stacks carry real test signal" and kept them.

  **On private, 0034 beat 0023 by +16u.**
- **The hedge.** 0038 (0023 averaged 50/50 with wide_lm) scored +11u CV and the best public so far (0.95309). It
  became the planned second final.

**Dead ends.**
- **0027:** GPT-2 BPE token keys made our best single model (0026, 0.95081) but added +0.8u to the stack.
- **TabPFN-3.5 at 200-320k context:** saturated by 200k, -0.8u
  ([studies/tabpfn_context](../studies/tabpfn_context/README.md)).
- **RTD-pretrained column transformer:** -1.0u to -1.5u, ~7.3 GPU-h
  ([studies/rtd_transformer](../studies/rtd_transformer/README.md)).

**What I took from it, too late.** Public was not independent evidence about wide_lm. Its notebook series was partly
steered by the public board. See the [post-mortem](../reports/postmortem.md).

## 8. Deep mining (11-18)

**The question.** Is there a new signal worth ≥ +20u anywhere?
[studies/deep_mining](../studies/deep_mining/README.md) had an exact 16-second refit harness and the
validation-auditor's sign-off.

All negative, all within ±5u (0039-0044): row order, near-duplicates, memorised original rows, forensic aggregates,
OOF kNN, the No Auth x CVV segment, original-only models, a Chow-Liu Bayes net.

The finding that explained the rest is the **generator fingerprint**: every categorical marginal is the original's
raised to 1/T with T ≈ 0.7. The labels are untempered: GReaT-style target-first sampling. The Bayes scorer is then the
tempered class-conditional likelihood ratio, which the public target-first LMs already estimate. That is why every
other family saturates.

## 9. Stacking strategies (11-18)

**The question.** Maybe the combiner, not the members, was the limit. We tried 23 strategies on two pools, all nested
(0048-0098): [studies/stack_strategies](../studies/stack_strategies/README.md).

- **Step 0 found a bug:** sklearn's `newton-cholesky` stops ~1 objective unit short on these collinear members, and
  where it stops depends on the BLAS thread count. Every refit since uses exact damped Newton.
- **Clean pool:** nothing beat the plain recipe. Non-negative weights cost -30u, family-only -35u.
- **Full pool:** every "gain" was more weight on wide_lm (corr(β, gain) +0.75).
- **The C-bag (0052):** averaging the fits at all 5 C was the one consistent gain: +1.2u (4/5), +2.8u on the clean
  pool. It is the recipe of every later stack.

## 10. Own generator LMs on Kaggle T4 (11-19 – 11-20)

**The question.** Can our own generator LM add what the four public LMs do not? Three arms ran on folds 0-1, with the
rule fixed first ([studies/lm_generator](../studies/lm_generator/README.md)):
- GPT-2 small (control);
- GPT-2 medium: overfits from epoch 4, rejected;
- distilgpt2 on natural text (n42): promoted, +4.2u / +2.8u on folds 0 / 1.

The full run of n42 (0103) scored 0.94974, and **0104 = 0052 + n42 gave +1.0u, 4/5.** Folds 2-4, unseen at promotion,
gave -0.2u. The screen's gain was mostly selection among three arms on the same two folds.

**Coverage check** ([studies/lm_coverage](../studies/lm_coverage/README.md)): over all 64 subsets of six LMs, the LM
channel saturates at the 4th LM (+2.2, +0.7, +0.2, -0.1u for one more). We stopped training LMs of this recipe.

## 11. Public PyTabKit NN members (11-20 – 11-21)

**The question.** Do the newer public NNs add anything?

Three members, all on our folds and checked for their stop rule:
- megayak's 8-seed RealMLP (0106);
- yekenot's RealMLP (0107);
- yekenot's TabM (0108).

**0109 = 0052 + all three: +7.2 ± 2.5u, 5/5**, the clearest gain since 0023. It holds without the wide stacks (+8.4u)
and on a seed-7 outer split (+7.3u) ([studies/public_members_scout](../studies/public_members_scout/README.md)). A
refit test showed that none of the gain comes from the scored folds' labels
([studies/tabm_seeds](../studies/tabm_seeds/README.md)).

**Dead end.** Our own 8-seed TabM (0111) added +0.2u: discard. 0108's edge was seed luck, not leakage.

## 12. Endgame six (11-21)

**The question.** The six open backlog ideas, each with a fold-0 proof of concept and a gate set in advance
([studies/endgame_six](../studies/endgame_six/README.md)):

| Idea | Result |
|---|---|
| Train on 90% / multi-split averaging (GBDT, RealMLP) | +0.4 to +1.5u each, +1.8u together (0132, t 1.1) |
| Pseudo-label student | -0.2u vs its control |
| TabICL (60k / 150k context) | -0.5u / -0.1u |
| Class-conditional flow | AUC 0.875, -1.8u |
| **Distillation of 0109** | the student beat its teacher by **+136u**, then fell to +0.03u once the leak was removed |

The distillation leak is the competition's sharpest lesson about the pool. Five members (the two wide stacks, sadam's
v6 GBDTs, slimypunk's TabPFN) are built on other splits. Their prediction for a fold-0 row was trained on other fold-0
rows, so anything fitted on the stack's OOF carries labels across folds. We also found that our earlier GBDTs
early-stopped on the scored fold had been +28u optimistic. `train_gbdt.py --es-inner 0.1` fixes it.

## 13. Public GPT-2 Storyteller members (11-23)

mojjeed's and davutkursun's GPT-2 "Storyteller" runs, checked to be on our folds with fixed epochs: **0135 = 0109 +
both, +4.8u, 4/5**. Best public: 0.95331.

## 14. The LM family: replica, Detective, anywhere (11-24 – 11-26)

**The question.** The S6E10 winner read the generator three ways. Our pool had only target-first LMs. Do the other
readings add?
- **Replica LLR (0136):** distilgpt2 trained on the 20k original rows only, never shown a synthetic label. Its
  log q(x | y) at T 0.7 scores 0.93690 alone. It adds +1.4u, 4/5
  ([studies/replica_llr](../studies/replica_llr/README.md)).
- **Detective (0146):** label-last, 2-way loss: +1.5u on 0109, 5/5.
- **Anywhere-label LM (0147, 0148):** GReaT's loss with the label anywhere, two readouts: +1.7u, 4/5
  ([studies/detective](../studies/detective/README.md)).

Every gate was written in the study README before the result. **0152 = 0135 + all five LM-family members: +6.0u, 4/5,
t 2.09**, more than the sum of the singles. It became final #1 and scored **private 0.94962**. The leave-one-out puts
the replica, the cheapest to train, first (+2.5u).

**Dead ends.**
- **LM typicality (0142):** -1.5u.
- **Top-50 replica truncation:** -0.1u.
- **3-replica bag:** -0.3u; the replica family is saturated.
- **Per-field replica LLR:** +0.3u.
- **Semi-supervised anywhere LM** with unlabeled rows: +0.3u, t 0.42, 32 GPU-h.

## 15. Last recon and the finals (11-30)

- **New public bank.** sametsssx published 58 members on our split. We dropped 8: 3 pseudo-label members on another
  split and the undocumented distillation students. **0216 = 0152 + the clean 50: +3.8u, 5/5**, positive on six stack
  splits. An audit put the honest gain at ~1-3u, since part of the bank was tuned on all folds.
- **The finals.** We picked **0152 + 0217**, where 0217 is 0216 hedged 50/50 with wide_lm. Private: 0152 0.94962,
  0217 0.94917, 0216 (not picked) 0.94966.

## Turning points

- **11-14: our folds equal the public banks' folds.** The stack became the model, and the question changed from "build
  a better model" to "find what the pool lacks". 0004 → 0007: +0.0027.
- **11-17: the wide stacks are leaky, and public seemed to say they help anyway.** The second final became a wide_lm
  hedge on that evidence. All six hedges lost 42-49u on private; 0034 without the wide stacks gained +16u.
- **11-18: the generator fingerprint** (tempered GReaT). It explained why every family saturates, and pointed the GPU
  budget at generator readings the pool lacked. Phase 14 gave the final's last +6u.
- **11-21: the distillation leak.** It showed how far other-split members reach. After that, no student or OOF
  neighbour model was built on the full pool.

## What I would do differently

- **No hedge on a member whose CV I had already called leaky.** Our CV-best pair would have finished ~430th. 0034's
  +16u private edge says the wide stacks may have cost something even as fitted members.
- **Spend the late GPU budget on width.** The 2nd place folded ~2,500 cheap GBDTs into 40 group-average columns and
  used a forward-selection stacker. Their CV on the same split was 0.95330, against our 0.95261.
- **Judge each member against a near-copy control**, not against zero. The stacker's reweighting alone reads ~+0.7u.
- **Self-supervised pretraining on train+test deserved one more, simpler try.** It was the 2nd place's largest single
  gain (+7u); our three variants (AO-ARM, RTD, semi-supervised LM) stayed within noise.

## Reproducing a step

Every record in [experiments.md](experiments.md) lists the command it ran and links the code it ran from. To run a
step as it ran:
1. `git checkout <commit>`, using the code link's commit.
2. Run its command.

The snapshot commits live under `refs/kg/`; `git fetch origin 'refs/kg/*:refs/kg/*'` fetches them. The whole working
tree at the end of the competition is the tag `playground-series-s6e11-workbench`.
