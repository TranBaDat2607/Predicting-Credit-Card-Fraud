# 41st place (solo, silver): a provenance-checked stack of shared OOF banks + GPT-2 readings of the generator, and the hedge that cost 45e-5

Thanks to Kaggle for another Playground month. Most of this stack is other people's work, published as honest OOF
predictions on the shared `StratifiedKFold(5, shuffle=True, random_state=42)` split:
- @goodpjw2008: the OOF bank, compact LMs, GLM-boost and the wide stacks;
- @mathsonchain;
- @megayak: the target-first LM and RealMLP;
- @masayakawamata;
- @amanatar, and the authors of the q17 streams;
- @yekenot;
- @mojjeed and @davutkursun: GPT-2 Storyteller;
- @sametsssx.

Thank you all.

**Result:** private 0.94962, public 0.95323 (final pick), rank 41 of 3,769.
**Code:** https://github.com/TranBaDat2607/Predicting-Credit-Card-Fraud: [`solution/`](https://github.com/TranBaDat2607/Predicting-Credit-Card-Fraud/tree/master/solution) has the final pipeline; [`journey/`](https://github.com/TranBaDat2607/Predicting-Credit-Card-Fraud/tree/master/journey) has all 217 experiments, phase by phase, with dead ends and the code each one ran.

This competition was a stacking contest on a shared split. The question for each new column was never "is it a good
model?" but "is it honest on our folds, and does it carry something the pool lacks?" My score is ~95% public
members by count. What I added:
- strict provenance checks on what went in;
- an exact-solver C-bag stacker;
- five GPT-2-family members that read the generator in ways the public pool did not.

The most useful thing I can share is a mistake. My second final hedged with a public wide stack that I knew was
leaky, and it lost 45e-5 on private.

## TL;DR

- **One frozen split = the public banks' split.** I checked every bank row for row, and checked each member's split and
  early-stop rule. Members early-stopped on the scored fold, and 10-fold members, stayed out.
- **Stacker:** L2 logistic regression on logit-ranked members. Exact damped Newton (sklearn's `newton-cholesky` stops
  short on collinear members, by an amount that depends on the BLAS thread count). The final fit is the average of the
  fits at C ∈ {0.003 … 1} (C-bag) instead of picking a C.
- **Generator readings:** the data looks like tempered GReaT sampling (T ≈ 0.7). Beyond the public target-first LMs I
  added:
  - a replica LM trained only on the 20k original rows;
  - a label-last "Detective";
  - a label-anywhere LM.

  Together they added +6.0e-5 CV (4/5 folds) and moved private from 0.94957 to 0.94962.
- **CV tracked private** at Spearman 0.99 among my 11 plain stacks, with steps of 4-5e-5 resolved.
- **Every 50/50 hedge with the wide_lm stack lost on private:** 6 out of 6, each by 42-49e-5, even though each gained
  on CV and on public.

## Data and validation

- **Data:** 700k train rows, 24 features, 1.67% positive. Adversarial AUC 0.4985 (no shift).
- **Signal:** nearly additive. A depth-1 GAM comes within 3-6e-4 of 4-leaf trees.
- **The lever:** exact values and their digits, which repeat with their own fraud rates. Nested, in-fold target
  encoding of exact values, digit prefixes and GPT-2 BPE tokens of the CSV strings took a 4-leaf LightGBM from 0.94770
  to 0.94965, and 0.95081 with GLM-boost.
- **The generator:** every categorical marginal equals the original's raised to 1/T with T ≈ 0.7, while the label
  marginal is untempered. That is what GReaT-style target-first sampling produces. The Bayes scorer is then a tempered
  class-conditional likelihood ratio, which the public target-first LMs already estimate. This explains why almost
  every other model family saturated in the stack.
- **Noise:** the paired SE between two close stacks was ~4e-5. I judged every change by its paired per-fold deltas
  and re-checked keepers on a second outer split (seed 7).

## The stack

| Step | CV | Public | Private |
|---|---:|---:|---:|
| own LightGBM + value TE (0004) | 0.94965 | 0.95052 | 0.94738 |
| stack of public banks on our split (0007, 99 members) | 0.95233 | 0.95292 | 0.94914 |
| + amanatar's q17 streams, minus one 10-fold member (0023) | 0.95240 | 0.95303 | 0.94934 |
| C-bag stacker (0052) | 0.95244 | 0.95297 | 0.94941 |
| + public RealMLP x2 and TabM (0109) | 0.95251 | 0.95309 | 0.94942 |
| + public GPT-2 Storyteller x2 (0135) | 0.95255 | 0.95331 | 0.94957 |
| **+ own replica, n42 LM, Detective, anywhere LM x2 (0152, final)** | **0.95261** | **0.95323** | **0.94962** |
| + sametsssx's clean 50 (0216, not picked) | 0.95264 | 0.95319 | 0.94966 |

### The own LM members (distilgpt2, Kaggle 2x T4)

- **n42:** target-first on natural-text rows (GReaT format), scored by Bayes over both labels. 0.94974 alone.
- **Replica LLR:** trained on the 20k original rows only, never shown a synthetic label. log q(x | y) at T 0.7 over 8
  field orders, LSE. 0.93690 alone, yet the biggest leave-one-out share in the final (+2.5e-5). It is the cheapest of
  the five to train (4.4 GPU-h).
- **Detective:** label-last, 2-way loss, 2 epochs, initialised from the replica.
- **Anywhere:** GReaT's loss with the label at any position, 8 epochs, with two readouts (label last, label first).

Each had a gate written down before its 5-fold run. Singly they add +1.4 to +1.7e-5; together +6.0e-5 (t 2.09), more
than the sum of the singles.

## What I'd share as useful

1. **A hedge with a leaky member is still a weighted blend with a leaky member.**
   - goodpjw2008's wide LM stack is built partly from members on other splits and members early-stopped on the scored
     fold. So its OOF has seen our validation rows: alone it scored 0.95257, above my whole stack.
   - Averaging it 50/50 with my stack gained +4 to +11e-5 CV and +5 to +11e-5 public, six times. On private it lost
     42-49e-5, six times.
   - I trusted public as a second opinion, but that notebook series was partly steered by the public board, so public
     and CV shared the bias. When two signals have a common cause, they count as one vote.
   - My CV-best pair of finals would have placed ~430th. The plain stack I kept as the other final is the one that
     scored.
2. **Anything fitted on the stack's OOF leaks through other-split members.** A distilled student of my stack beat its
   own teacher by +136e-5 in CV. Removing the five members built on other splits made it +0.03e-5. If you distill or
   fit a model on OOF neighbours, build the teacher only from same-split members.
3. **Price a family before training more of it.**
   - Leave-out and subset curves showed the LM channel saturating at its 4th LM (+2.2, +0.7, +0.2, -0.1e-5 for each
     additional one) and the PyTabKit NNs at 3.
   - That saved dozens of GPU-hours that would have gone to more seeds.
   - What still paid was a *different reading* of the generator (replica, label-last, label-anywhere), not another
     target-first seed.

## What didn't work, and what I missed

- **Within noise of the stack (±5e-5):**
  - own models: an MLP with masking augmentation, a from-scratch any-order AO-ARM pretrained on train+test, an
    RTD-pretrained column transformer, TabPFN-3.5 at 200-320k context, TabICL, a class-conditional flow;
  - training tricks: pseudo-labels, training on 90% of the rows, multi-split averaging;
  - stacking: 23 stacker strategies (non-negative, per-family, level 3, AUC refinement);
  - the semi-supervised anywhere LM;
  - deep mining: row order, near-duplicates, memorised original rows, kNN, segments.
- **Zero-fraud zones:** the wide public zones cost -30e-5 when re-derived inside the folds, and the narrow one was
  noise. I didn't use them.
- **What the 2nd place had that I didn't** (same split, their CV 0.95330 against my 0.95261):
  - ~2,500 GBDTs folded into 40 group-average columns;
  - a forward-selection stacker with a bootstrap check;
  - a self-supervised transformer pretrained on train+test, their largest single gain. My three self-supervised
    variants never cleared noise, and I don't know yet why theirs did.

## AI assistance

I ran this competition with Claude Code (the kaggle-grandmaster plugin) as a pair. It:
- wrote most of the code;
- ran and logged the experiments to a ledger;
- drafted the study READMEs and this post.

I chose the directions, approved each GPU run and every submission, and chose the finals.

## References

- 2nd place write-up (Altan Sener), 67th (Ravi Ramakrishnan), 103rd (Masaya Kawamata): the post-competition
  comparison in my [post-mortem](https://github.com/TranBaDat2607/Predicting-Credit-Card-Fraud/blob/master/reports/postmortem.md).
- Borisov et al., *Language Models are Realistic Tabular Data Generators* (GReaT), ICLR 2023.
- Playground S6E10 winning write-ups (target-first LM, replica, Storyteller/Detective).
