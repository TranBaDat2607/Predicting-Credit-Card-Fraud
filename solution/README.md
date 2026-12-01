# Final solution

An L2 logistic-regression stack ("C-bag": the average of exact-Newton fits at five C values, on logit-ranked
members) over 118 out-of-fold members. 112 of them are public OOF predictions (almost all on the same 5-fold split), and 6 are
our own: a GBDT and five GPT-2-family generator members, which add the last +6u. **Private 0.94962, rank 41 / 3,769 (silver).** How it was
reached: [`../journey/`](../journey/README.md).

## Pipeline

```mermaid
flowchart LR
  data["train.csv / test.csv<br/>700k / 300k rows, 24 features"] --> folds["folds.csv<br/>SKF(5, shuffle, seed 42)"]
  folds --> own["own members<br/>LGBM + nested value/digit TE (0004)<br/>n42 target-first LM (0103)<br/>replica LLR (0136)<br/>Detective (0146)<br/>anywhere-label LM (0147, 0148)"]
  folds --> pub["public OOF banks on the same split<br/>goodpjw2008, mathsonchain, megayak, masayakawamata,<br/>amanatar q17, yekenot, mojjeed, davutkursun"]
  own & pub --> stack["C-bag logistic stack<br/>logit-rank, exact Newton, C in {0.003 .. 1}"]
  stack --> sub["0152 = final #1<br/>private 0.94962"]
  stack --> hedge["50/50 logit-rank with wide_lm"] --> sub2["0217 = final #2<br/>private 0.94917"]
```

- **Validation.** One frozen split, `StratifiedKFold(5, shuffle=True, random_state=42)` on `is_fraud`
  (`data/folds.csv`). It is the split most public OOF banks used, so we checked their members row for row and pooled
  them without leakage. Members trained on another split, or early-stopped on the scored fold, were kept out. The one
  exception is goodpjw2008's two wide stacks, which were built partly from such inputs. They stay in the pool as
  fitted members (weights ~0.4 each) but are not used as a fixed 50/50 hedge, which is what 0217 does.
- **Stack.** Every member's OOF and test predictions are turned into logit ranks and standardised on the OOF rows. In
  each outer fold, the stacker is fitted with exact damped Newton at C ∈ {0.003, 0.01, 0.03, 0.1, 1.0} and the five
  fits are averaged (no C choice). Sklearn's `newton-cholesky` stops short on these collinear members, by an amount
  that depends on the BLAS thread count
  ([studies/stack_strategies](../studies/stack_strategies/README.md)).
- **Own generator members.** GPT-2-family models (distilgpt2) read each row as text:
  - **n42:** a target-first LM trained on natural-text rows, scored by Bayes over both labels;
  - **replica:** an LM trained on the 20k original rows only, which never sees a synthetic label: log q(x | y) at the
    generator's temperature 0.7;
  - **Detective:** label-last, with a 2-way loss;
  - **anywhere:** label-anywhere, with GReaT's loss and two readouts.

  These added +6.0u to the stack together (1u = 1e-5 AUC;
  [studies/detective](../studies/detective/README.md), [studies/replica_llr](../studies/replica_llr/README.md)).

## The finals

| Final | What it is | CV | Public | Private | Code |
|---|---|---:|---:|---:|---|
| **0152** | 0135 + five LM-family members (replica 0136, n42 LM 0103, Detective 0146, anywhere 0147/0148) | 0.95261 | 0.95323 | **0.94962** | [`stack_plus.py`](../studies/lm_generator/stack_plus.py) |
| 0217 | 0216 (0152 + sametsssx's clean 50 members) averaged 50/50 in logit-rank with goodpjw2008's wide_lm stack | 0.95268 | 0.95327 | 0.94917 | [`avg_blend.py`](../src/avg_blend.py) |

Kaggle scores a team by its better final: 0.94962. The best private of any submission was 0216 (0.94966). The wide_lm
hedge cost 0.0004-0.0005 on private every time it was used
([post-mortem](../reports/postmortem.md)).

The chain of decisions behind 0152 (`kgkit ledger lineage 0152_stack-0135-lm5`):

| Record | Change | CV |
|---|---|---:|
| 0001 | LightGBM on raw features | 0.94646 |
| 0003 | 4 leaves | 0.94770 |
| 0004 | + nested exact/digit value target encoding | 0.94965 |
| 0006 | logistic stack of 0004 + 41 public members | 0.95203 |
| 0007 | all public banks on our split (99 members) | 0.95233 |
| 0023 | + amanatar q17 streams, minus a 10-fold member | 0.95240 |
| 0052 | C-bag (average of the fits at 5 C) | 0.95244 |
| 0109 | + public PyTabKit RealMLP x2 and TabM | 0.95251 |
| 0135 | + public GPT-2 Storyteller x2 | 0.95255 |
| **0152** | + own replica LLR, n42 LM, Detective, anywhere LM x2 | **0.95261** |

## Hardware and time

- **Local:** Intel i5-12450H (12 threads), 15 GB RAM, no GPU. Every GBDT, every stack and every analysis ran here. A
  4-leaf LightGBM with nested TE takes ~2 min for 5 folds (0004: 133 s); the 0023 stack takes 6.5 min; a refit of
  the cached stack takes seconds.
- **GPU:** Kaggle 2x T4 sessions for the LMs and NNs. kgkit recorded 151 GPU-hours over 56 runs
  (`.kaggle-gm/gpu_runs.jsonl`); hand-written kernels were under-counted, so that is a lower bound.
  - The n42 LM costs ~7 h of training plus ~80 min of OOF scoring per fold on one T4.
  - The replica costs 4.4 GPU-h.
  - The Detective and the anywhere LM ran one fold per T4, in ~9.5 h sessions.

## Setup

```bash
pip install -r solution/requirements.txt      # versions the local pipeline ran with (Python 3.11)
kaggle competitions download -c playground-series-s6e11 -p data && unzip -o data/playground-series-s6e11.zip -d data
python -c "import pandas as pd; from sklearn.model_selection import StratifiedKFold as S; \
y=pd.read_csv('data/train.csv')['is_fraud']; f=pd.Series(-1,index=y.index); \
[f.__setitem__(v,k) for k,(_,v) in enumerate(S(5,shuffle=True,random_state=42).split(y,y))]; \
f.rename('fold').to_frame().to_csv('data/folds.csv',index=False)"   # reconstructed: the frozen split
```

The competition data is not in this repository: accept the competition's rules first. The scripts log every run with
kgkit's `Ledger` (from the kaggle-grandmaster Claude Code plugin); set `KGKIT_HOME` to the folder that holds the
`kgkit` package.

**Public OOF banks**, downloaded with `kaggle datasets download -d <owner>/<slug> -p data/ext/<slug> --unzip`:

| Path under `data/ext/` | Source | Used as |
|---|---|---|
| `s6e11-oof-bank` | goodpjw2008/s6e11-oof-bank | 70 GBDT / GLM / EBM / RealMLP members |
| `s6e11-fraud-series-artifacts` | goodpjw2008 | the two wide stacks' nested OOF (wide_lm: hedge only) and 5 GLM-boost seeds |
| `s6e11-compact-lm-seed7`, `s6e11-target-first-gpt2-seed-2026` | goodpjw2008 | target-first LM members |
| `s6e11-fraud-oof-test-17-single-models` | mathsonchain | 17 GBDT / GLM members |
| `s6e11-target-first-lm` | megayak | target-first LM member |
| `s6e11-gpt2-target-first-oof` | masayakawamata | target-first GPT-2 member |
| `s6e11-rank1-q17-meta-bundle` | amanatar | 9 streams (TabPFN, GBDT, RealMLP, GLM, VAE by their authors) |
| (0106-0108) | megayak/s6e11-realmlp-member, yekenot's RealMLP and TabM notebooks | PyTabKit NN members |
| (0133, 0134) | mojjeed, davutkursun (GPT-2 Storyteller notebooks) | GPT-2 members |

Member provenance (split, stop rule, what was left out and why) is in
[studies/public_members_scout](../studies/public_members_scout/README.md) and
[reports/public_work_2026-11-14.md](../reports/public_work_2026-11-14.md).

## Reproduce

Run from the repository root, in order. Each command is the `cmd` its ledger record ran (`kgkit ledger show <id>`),
except where marked *reconstructed*.

| Step | Command | Output | Time |
|---|---|---|---|
| 1. Own GBDT (0004) | `python src/train_gbdt.py --model lgbm --name lgbm_leaves4_valuete --params '{"num_leaves": 4, "learning_rate": 0.08}' --te exact,digit` | `artifacts/0004_*/` | 2 min |
| 2. Pool check (0023) | `python src/stack.py --name stack_pub_all_q17_nosameer --members-set all --add q17 --drop q17_sameer_glm10f` | `artifacts/0023_*/` | 6.5 min |
| 3. Stack cache | `mkdir -p work/dm && python studies/deep_mining/stack_cache.py` | `work/dm/stack0023_cache.npz` | 1 min |
| 4. Public NN / GPT-2 members | `studies/public_members_scout`, `studies/storyteller_members/build_storyteller.py` (OOF and test into `artifacts/0106..0108, 0133, 0134`) | `artifacts/<id>/` | min |
| 5. n42 LM (0103) | `python kernels/lm_tf/make_kernel.py ...` (see its docstring), push to Kaggle, then `python src/assemble_lm.py --seed 42 --name lm_n42 --base distilgpt2 --natural --dirs 'work/lmstate/*/lm/out/n42'` | `artifacts/0103_*/` | ~8 GPU-h per fold (estimate) |
| 6. Replica LLR (0136) | `kernels/replica_llr/make_kernel.py`, then `python studies/replica_llr/assemble.py --set 'data/ext/kout-s6e11-replica-llr-n42/out/n42*.npz' --variant t0.7 --agg lse --name replica_n42_t07` | `artifacts/0136_*/` | 4.4 GPU-h |
| 7. Detective, anywhere LM (0146-0148) | `kernels/detective/make_kernel.py`, then `python studies/detective/assemble.py --dirs ... --loss two_way --epochs 2 --name detective_d42` and `--loss any --epochs 8 --readout last\|tf` | `artifacts/0146..0148/` | 2x T4 sessions, ~9.5 h each |
| 8. Final stack (0152) | `python studies/lm_generator/stack_plus.py --name stack_0135_lm5 --add 0106_pub-megayak-realmlp8 --add 0107_pub-yekenot-realmlp-ptk --add 0108_pub-yekenot-tabm-ptk --add 0133_pub-mojjeed-storyteller-s42 --add 0134_pub-davutkursun-storyteller-s2027 --add 0136_replica-n42-t07 --add 0103_lm-n42 --add 0146_detective-d42 --add 0147_anyw-last-d42 --add 0148_anyw-tf-d42 --parent 0135_stack-0109-story2` | `artifacts/0152_*/` | seconds |
| 9. Submission | *reconstructed:* `python -c "import numpy as np, pandas as pd; t=np.load('artifacts/0152_stack-0135-lm5/test.npy'); pd.DataFrame({'id': pd.read_csv('data/test.csv')['id'], 'is_fraud': 1/(1+np.exp(-t))}).to_csv('subs/0152.csv', index=False)"` | `subs/0152.csv` | seconds |
| 10. Hedge (0217) | `python src/avg_blend.py --name hedge_0216_widelm --members 0216_stack-0152-sm50 ser:wide_lm_stack` | `subs/0217_*.csv` | seconds |

The full parameters, fold scores and code of every step: [journey/experiments.md](../journey/experiments.md).

## Entry points

| File | What it does |
|---|---|
| [`src/train_gbdt.py`](../src/train_gbdt.py) | LightGBM / XGBoost with nested exact, digit and GPT-2-BPE value target encoding, GLM-boost init, inner early stop |
| [`src/stack.py`](../src/stack.py) | the nested logistic stack over the public banks (member table, fold checks) |
| [`studies/deep_mining/stack_cache.py`](../studies/deep_mining/stack_cache.py) | caches 0023's member matrix for fast exact refits |
| [`studies/lm_generator/stack_plus.py`](../studies/lm_generator/stack_plus.py) | the C-bag stack with extra members: the finals' stack |
| [`src/avg_blend.py`](../src/avg_blend.py) | logit-rank average of two records (the hedge) |
| [`third_party/megayak_lm/lm_member.py`](../third_party/megayak_lm/lm_member.py) | megayak's CC0 target-first LM, patched for T4 and resumable sessions |
| [`kernels/*/make_kernel.py`](../kernels/) | write the Kaggle GPU kernels for the LM, replica, Detective, RTD, TabM and MLP runs |
| [`src/assemble_lm.py`](../src/assemble_lm.py), [`studies/replica_llr/assemble.py`](../studies/replica_llr/assemble.py), [`studies/detective/assemble.py`](../studies/detective/assemble.py) | turn kernel outputs into OOF and test members |
| [`src/metric.py`](../src/metric.py) | rank AUC, tested in [`tests/test_metric.py`](../tests/test_metric.py) |
