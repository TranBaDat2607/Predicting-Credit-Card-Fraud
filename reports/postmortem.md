# Post-mortem: playground-series-s6e11 (Predicting Credit Card Fraud, ROC AUC)

Written 2026-12-01 from `kgkit final`, `kgkit ledger sync-lb` and `kgkit ledger predictiveness`. Unit: 1u = 1e-5 AUC.

## Result

- **Private 0.94962, rank 41 of 3,769 (top 1.1%), silver.** The medal zone comes from Kaggle's progression table, which
  `kgkit final` computes itself; the API has no medal field. Gold ended at rank 17 (0.94968), silver at rank 188 (0.94945)
  and bronze at rank 376 (0.94925). The winner scored 0.95019.
- Public: 0.95331 best, rank 741. Moving from public 741 to private 41 was part of a large shake-up: none of the public
  top 10 finished in the private top 10, and the private winner was about 857th on public.
- 5 teams share 0.94962 (ranks 39-43), and no cut-off falls inside that tie. Gold was 6u away, with 22 teams in between.
  Inside that range the order is noise: our paired SE between two close stacks is ~4u.
- Finals (one plain stack and one 50/50 hedge):

  | id | what | CV | public | private |
  |---|---|---:|---:|---:|
  | 0152 | stack: 0135 + five LM-family members | 0.95261 | 0.95323 | **0.94962** (team score) |
  | 0217 | 50/50 logit-rank of 0216 with goodpjw2008's wide_lm stack | 0.95268 | 0.95327 | 0.94917 |

- Best private of any submission: **0216** (0152 + sametsssx clean-50 bank), 0.94966 (+4u, ranks 21-26). It was
  submitted on 11-30 but not picked. Its hedge 0217 was the final instead.

## What predicted private

From `kgkit ledger predictiveness` (Spearman with private, 95% bootstrap CI):

| set | n | CV -> private | public -> private |
|---|---:|---|---|
| every scored submission | 19 | +0.25 [-0.25, +0.67] | +0.24 [-0.33, +0.64] |
| top 10 by public | 10 | +0.37 [-0.34, +0.91] | +0.43 [-0.40, +0.81] |
| top 10 by CV | 10 | +0.37 [-0.35, +0.90] | +0.35 [-0.42, +0.79] |

These low figures come from one component, the wide_lm hedges. Leave out the six hedge files (0038, 0099, 0105, 0110,
0153, 0217) and the single GBDT, and 11 plain stacks remain. Among them **CV -> private Spearman is 0.99**, with 0034
set aside because it drops the wide stacks entirely and is not comparable. These stacks still hold goodpjw2008's two
wide stacks as fitted members (weights ~0.4 each). Their inflation is roughly shared, so it cancels in comparisons
between them. The CV ranked them right; the fixed 50/50 hedge broke it.

How each way of picking 2 finals would have scored:

| pick | private | rank |
|---|---:|---|
| best CV | 0.94917 | 426-431 |
| best public | 0.94957 | 72-82 |
| **ours** | **0.94962** | **39-43** |
| best possible (0216) | 0.94966 | 21-26 |

Public minus private: +0.0037 on average (SD 0.0003) over 19 files, which is a constant offset.

### The risky component: wide_lm (goodpjw2008's public wide LM stack)

Every hedge we built with wide_lm lost on private:

| hedge | parent | private delta | CV delta | public delta |
|---|---|---:|---:|---:|
| 0038 | 0023 | -42u | +11u | +6u |
| 0099 | 0052 | -44u | +9u | +11u |
| 0105 | 0104 | -44u | +9u | — |
| 0110 | 0109 | -42u | +6u | +7u |
| 0153 | 0152 | -49u | +5u | +5u |
| 0217 | 0216 | -49u | +4u | +8u |

Removing the wide stacks from the pool helped as well: 0034 (0023 without both wide stacks) scored +16u on private,
even though public said -38u (-4.6 public SE). We read that public result as "the wide stacks carry real test signal"
and kept them. That was wrong.

Why CV and public both pointed the wrong way:
- **CV:** wide_lm is built on inputs from other splits (10-fold and other-seed members, models early-stopped on the
  scored fold, stack-level OOFs). So its OOF has seen our validation rows. We knew this from 11-17 (#26) and labelled
  its CV "leaky".
- **Public:** goodpjw2008's notebook series was partly steered by the public board. Its public gain was built in, so
  public was not independent evidence. The 103rd-place write-up measured the same blend: public +45u, private -46u.

We kept the hedge because public seemed to confirm it twice. Two signals that share a cause count as one.

## What worked

- **One frozen split, the same as the public banks** (SKF 5, shuffle, seed 42). Every public OOF bank on that split
  became a free member. The stack (exact-Newton logistic regression on logit-ranks, nested C) was the backbone from
  0007 onwards.
- **Pooling with a provenance check.** We read each member's split and stop rule before pooling it: q17_sameer
  (10-fold), alexchilton (stopped on the scored fold) and sametsssx's pseudo-label members were caught and kept out.
- **Step-by-step gains that held on private:** 0007 0.94914 -> 0023 0.94934 -> 0052 0.94941 -> 0109 0.94942 -> 0135
  0.94957 -> 0152 0.94962 -> 0216 0.94966. Each step was decided on paired fold deltas and checked again on an outer
  seed-7 split.
- **Members:** public PyTabKit NN members (+7u), GPT-2 Storyteller members (+5u), and LM-family members (replica LLR,
  n42 distilgpt2 LM, Detective, anywhere LM: +6u together, more than the sum of the singles).
- **Pricing a family before training more of it** (leave-out and subset curves) saved many GPU hours (LM, NN and
  TabM families).
- **A final pair split across the uncertainty.** Our CV would have picked 0217 + 0153 and landed at rank ~430. The
  plain stack 0152 carried the team.

## What did not work

- The wide_lm hedge (above): about -45u each time, the largest single error of the competition.
- Own generative members that start from labels only: AO-ARM, RTD transformer, class-conditional flow, own GPT-2
  seeds, TabPFN/TabICL, masking and reconstruction, semi-supervised anywhere LM. All landed within noise of the
  stack.
- Deep mining of the raw features (row order, near-duplicates, kNN, segments): no new signal.
- Stacker strategies 0048-0099: every apparent gain was extra weight on wide_lm.
- Distillation: the student leaked through the members built on other splits (+136u fake).

## What the winners did (write-ups as of 12-01)

- **2nd (Altan Sener, 0.95006; CV 0.95330 on our exact split):**
  - 274 members, with ~2,500 GBDTs collapsed into 40 group-average columns;
  - a GLM + boost backbone;
  - a **self-supervised transformer pretrained on train + test** (masked fill-in, then fine-tune): +7u, their largest
    single gain;
  - a forward-selection stacker ("LAPS", pairs, bootstrap-checked, 16 seeds) blended 65/35 with a group-penalised
    logistic stack;
  - the zero-fraud rule (merchant_risk_score < 12.8 to the bottom);
  - each new member judged against a near-copy control (+0.7u is the copy's own effect);
  - a stack containing board-tuned public models gave their best public (0.95425) and their worst private.
- **67th (Ravi):** a logistic stack over 529 columns, CV 0.95301, private 0.94959. Their 80/20 public blend fell to
  0.94632.
- **103rd (Masaya):** CV stopped tracking private after 11-12 once selection reused the same OOF. Nested deltas went
  to zero. Their wide-stack blend scored -46u on private. Keeping one same-split final saved them.

Which of our ideas matched theirs:
- **Same split, public banks pooled:** yes.
- **GLM-boost and digit/value TE:** yes.
- **LMs:** yes.
- **Zero-fraud zone:** we tested the wide zones (-30u) and the narrow cut-off (+0.3u, noise) and did not use it.
  Masaya measured +1u on private.
- **Self-supervised pretraining on train + test:**
  - we tried it three times: AO-ARM with train+test pretraining, an RTD transformer on train+test, and an LM with
    unlabeled rows;
  - none cleared noise in our stack;
  - the 2nd place's version (a masked fill-in transformer, fine-tuned) added +7u to theirs.
  - What differed is unknown (the architecture? their stack lacked our LM members?).
- **Not tried:** thousands of GBDTs as group averages, and the LAPS forward-selection stacker.

The gap to 2nd is ~0.0007 CV on the same split, and it is real: about half of it is in their own 139 members.

## Validation lessons

1. **A leaky member does not show in CV.** wide_lm's OOF was inflated, so every recipe that weighted it "won" CV. Keep
   other-split columns out of anything that learns weights and out of every hedge. A hedge is still a weighted blend.
2. **Public is not independent of a board-steered public member.** Before treating public as a second vote, ask
   whether the component was shaped by the board.
3. **CV tracked private at Spearman 0.99** among the plain stacks, down to 4-5u steps. Trust it, and drop what breaks
   it.
4. Our CV-best pick (0217 + 0153) would have placed ~430th. Our pair survived only because one final was a plain
   stack without the hedge. 0034 (no wide stacks at all) also beat 0023 on private by +16u, so the wide stacks probably
   cost something even as fitted members. That was never tested on the later pools.

## Process lessons

- Time went to many single-family generative members (GPU-heavy: 30+ GPU-h for the semi-supervised LM alone), and
  most landed in noise. The 2nd place spent the same compute on width: thousands of cheap GBDTs and a better stacker.
- The leak in wide_lm was flagged on 11-17 but kept for "real public signal". The cheap test was already there:
  0034's private-like behaviour on an outer split, or simply no hedge. A pre-registered rule ("no other-split column
  in any final") would have cost nothing.
- Good habits: decisions logged, a pre-registered gate for each GPU run, an outer-split re-check, and a provenance
  audit of public banks.

## Five reusable takeaways

1. **No other-split or board-steered member in a final, hedge included.** Measure its inflation once (leave it out,
   then check on an outer split). If CV and public both like it, look for a shared cause before counting two votes.
2. **Among comparable stacks, CV ranks private; use it.** S6E11: Spearman 0.99 over 11 plain stacks, steps of 4-5u
   resolved. Keep one final that is the plain CV-best stack, with no hedge on a suspect member.
3. **Judge a member against a near-copy control,** not zero: the stacker's reweighting alone reads ~+0.7u.
4. **Spend late compute on width before depth:** many cheap diverse GBDTs folded into group averages, plus a
   forward-selection stacker, beat one more expensive generative member that the pool already covers.
5. **Self-supervised pretraining on train + test can still pay** (2nd place +7u) even when our three versions did
   not. Try the simple masked fill-in transformer, fine-tuned, before the exotic variants.
