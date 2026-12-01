# Playground Series S6E11: Predicting Credit Card Fraud

Rank synthetic credit-card transactions by their probability of fraud (`is_fraud`), scored by ROC AUC.
[Kaggle competition](https://www.kaggle.com/competitions/playground-series-s6e11)

| | |
|---|---|
| **Private leaderboard** | **0.94962, rank 41 / 3,769 (top 1.1%), silver** |
| Public leaderboard | 0.95331 (best), rank 741 |
| Winning private score | 0.95019 |
| Finals | 0152 (plain stack): private 0.94962; 0217 (wide_lm hedge): private 0.94917 |
| Dates | 2026-11-01 → 2026-11-30, file submissions |

Standings read 2026-12-01 with `kgkit final`. The medal zone is computed from Kaggle's progression table: gold to
rank 17 (0.94968), silver to rank 188 (0.94945). Five teams share 0.94962 (ranks 39-43).

**The problem.** The data has 700k training rows, 24 features and 1.67% fraud, generated from a 20k-row original dataset by what looks like a GReaT-style
language model at temperature ~0.7 ([deep mining](reports/deep_mining.md)). The signal is nearly additive and lives in the exact values and their digits.
Most public notebooks share one 5-fold split and publish their OOF predictions, so the contest became one of stacking
and member provenance. The public board was heavily probed, and its top did not survive: by the 67th-place write-up's count, none of
the public top 10 finished in the private top 10.

![Public versus private score of all 19 submissions: private is 0.0037 below public on average, and the six wide_lm hedges fall furthest](docs/figures/public_vs_private.png)

**Two ways in.**
- [The final solution](solution/README.md): the pipeline and the commands that reproduce it.
- [How it developed](journey/README.md): 15 phases and 217 experiments, what worked, the dead ends, and the code each
  experiment ran.

## My work and other people's work

The final stack 0152 has 118 members. **112 are public OOF predictions** made by other Kagglers on the same split. Our
own work is the 6 other members, the validation and provenance checks that decided which public members could go in,
and the stacker.

**Mine**
- **Value-TE GBDT:** shallow LightGBM / XGBoost with nested exact, digit and GPT-2-BPE value target encoding, plus
  GLM-boost ([`src/train_gbdt.py`](src/train_gbdt.py)). 0004 is in the final; 0026 (0.95081) was the best own single
  model.
- **Generator-reading LM members**, which add +6.0u to the stack together (1u = 1e-5 AUC):
  - n42 target-first distilgpt2 (0103);
  - replica LLR trained only on the original rows (0136);
  - label-last Detective (0146);
  - label-anywhere LM, two readouts (0147, 0148).

  Code: [`kernels/`](kernels/), [`studies/detective`](studies/detective/README.md),
  [`studies/replica_llr`](studies/replica_llr/README.md).
- **The stacker:** a C-bag of exact-Newton logistic fits on logit ranks
  ([`studies/stack_strategies`](studies/stack_strategies/README.md),
  [`studies/lm_generator/stack_plus.py`](studies/lm_generator/stack_plus.py)).
- **Provenance audits** of every public member (split, stop rule, leak tests), which kept out early-stopped and
  other-split members ([`studies/public_members_scout`](studies/public_members_scout/README.md),
  [`studies/endgame_six`](studies/endgame_six/README.md)).

**From public work**
- goodpjw2008: the 70-member [OOF bank](https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank), compact LMs,
  GLM-boost seeds, and the wide stacks (wide_lm is the hedge in 0217).
- mathsonchain: 17 single models.
- megayak: the target-first LM ([CC0 code](third_party/megayak_lm/lm_member.py), vendored and patched) and the 8-seed
  RealMLP member.
- masayakawamata: the target-first GPT-2.
- amanatar: the rank1-q17 bundle, with streams by slimypunk, sadamtorres, yekenot, alexchilton, daoviet and megayak.
- yekenot: PyTabKit RealMLP and TabM.
- mojjeed and davutkursun: GPT-2 Storyteller runs.
- sametsssx: 50 members, in 0216/0217 only.
- Ideas: Chris Deotte's target-first LM recipe and the S6E10 winners' write-ups (replica, Detective, Storyteller).

## What moved the score

| Step | CV | Public | Private |
|---|---:|---:|---:|
| 0004 own LightGBM + value TE | 0.94965 | 0.95052 | 0.94738 |
| 0007 stack of public banks | 0.95233 | 0.95292 | 0.94914 |
| 0023 + amanatar q17, minus a 10-fold member | 0.95240 | 0.95303 | 0.94934 |
| 0052 C-bag stacker | 0.95244 | 0.95297 | 0.94941 |
| 0109 + public RealMLP x2, TabM | 0.95251 | 0.95309 | 0.94942 |
| 0135 + public GPT-2 Storyteller x2 | 0.95255 | 0.95331 | 0.94957 |
| **0152 + own LM-family members (final)** | **0.95261** | **0.95323** | **0.94962** |
| 0216 + sametsssx clean 50 (not picked) | 0.95264 | 0.95319 | 0.94966 |
| 0217 = 0216 hedged 50/50 with wide_lm (final) | 0.95268 | 0.95327 | 0.94917 |

Pooling the public banks gave the big step. The members the pool lacked gave the last 0.0003 private. The wide_lm
hedge looked better on CV and public every time and lost 0.0004-0.0005 on private every time.

## What I learned

- **A leaky member does not show in CV, and public cannot vouch for it if the board shaped it.** All six wide_lm hedges
  gained 4-11u in CV and 5-11u on public, then lost 42-49u on private (6 of 6).
- **CV ranked private correctly among comparable stacks**: Spearman 0.99 over the 11 plain stacks, with steps of 4-5u
  resolved. Over all 19 submissions it is only 0.25 [-0.25, +0.67], because of the hedges
  ([post-mortem](reports/postmortem.md)).
- **Price a family before training another member of it.** The LM channel saturated at its 4th member, and so did the
  NN family at 3; a leave-out and a subset curve showed it before any GPU was spent
  ([`studies/lm_coverage`](studies/lm_coverage/README.md)).

## Repo guide

| Path | What |
|---|---|
| [`solution/`](solution/README.md) | Start here for the result: the final pipeline and how to reproduce it |
| [`journey/`](journey/README.md) | How it developed, phase by phase; [`journey/experiments.md`](journey/experiments.md) lists every experiment |
| `src/` | training (`train_gbdt.py`, `train_mlp.py`, `train_*.py`), stacking (`stack.py`, `avg_blend.py`), LM helpers (`assemble_*.py`, `lm_handoff.py`, `make_tokens.py`), Kaggle tools (`submit_ipv4.py`, `kaggle_logstream.py`), `metric.py` |
| `studies/` | one folder per analysis that decided something, each with a README: question, result, ledger ids |
| `kernels/` | generators for the Kaggle GPU kernels (LMs, replica, Detective, RTD, TabM, MLP, TabPFN) |
| `third_party/` | megayak's CC0 target-first LM, patched |
| `reports/` | recon, EDA, deep mining, the day-by-day [journal](reports/journal.md), [final selection](reports/final-selection.md), [post-mortem](reports/postmortem.md) |
| `.kaggle-gm/` | the experiment ledger (every run's CV, folds, params, command, code), backlog, submissions |
| `docs/figures/` | public vs private, private over time, CV vs private |

## Reproduce

Local work ran on a 12-thread laptop CPU. The LM and NN members ran on Kaggle T4s, at least 151 GPU-hours in all. The
steps, as commands, are in [`solution/README.md`](solution/README.md). The competition data is not in this
repository: accept the competition's rules, then `kaggle competitions download -c playground-series-s6e11`.

## Credit

Everyone listed under *From public work*, for publishing honest OOF predictions on a shared split. The 2nd, 67th and
103rd place write-ups, for the post-competition comparison in the [post-mortem](reports/postmortem.md). The experiments
were run and logged with the kaggle-grandmaster Claude Code plugin (kgkit ledger).

## License

My code: MIT ([LICENSE](LICENSE)). The competition data belongs to the competition and is not included. Third-party
work keeps its authors' licenses:
- megayak's `lm_member.py` is CC0;
- the public OOF datasets and notebooks listed above are not redistributed here (see each Kaggle page).
