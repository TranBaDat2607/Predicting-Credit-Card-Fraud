# Kaggle competition: playground-series-s6e11

Workspace managed by the **kaggle-grandmaster** plugin. Read this before every session.

## Facts (keep updated — `.kaggle-gm/competition.json` is the source of truth)

- Metric: **auc** (higher is better). The exact implementation lives in `src/metric.py` and is unit-tested against a known value.
- Task: tabular — target: `is_fraud`
- Code competition: no
- Final deadline: 2026-11-30 (always confirm on the competition page; deadlines are 23:59 UTC)

## Layout

```
data/         competition files and anything made from them (never edited, never committed)
src/          the pipeline: training / inference scripts and the modules they share (committed)
studies/      one folder per analysis a decision rests on: its script + a README (question, result, ledger ids)
notebooks/    exploration only, numbered (01_eda.ipynb); anything that matters moves into src/ or studies/
kernels/      Kaggle notebooks / datasets you write (code-competition inference); `gpu build` writes to .kaggle-gm/build/
third_party/  code that is not yours: a vendored kgkit (`kgkit vendor third_party/`), cloned libraries
work/         scratch, ignored by git: probes, quick checks, logs, downloads
artifacts/    per-experiment OOF + test predictions + models (artifacts/<exp_id>/, ignored)
subs/         submission CSVs, named after the experiment id (ignored)
reports/      EDA, recon, adversarial validation, final selection, post-mortem, journal.md (markdown; logs go in work/)
.kaggle-gm/   competition.json (facts), ledger.jsonl (every experiment), backlog (committed); remote/, build/ ignored
```

When the competition ends, `/kaggle-grandmaster:kg-showcase` adds `solution/` (the final pipeline, for readers who want
the result) and `journey/` (how the ideas developed, written from the ledger) and makes the repo presentable. It can
only tell the journey the ledger recorded, so rule 9 below matters from day one.

## Non-negotiable rules

1. **The CV scheme is frozen** in `data/folds.csv` (or a documented time split). Every model uses those exact folds so OOFs are blendable. Change it only with a written reason in the ledger notes, and then re-run the models that matter.
2. **Every run is logged** with `kgkit.experiment.Ledger().log(...)` — CV, fold scores, params, features, OOF and test predictions. No unlogged results, no "I think it was 0.812".
3. **One change per experiment, compared and decided.** Compare against the *accepted baseline* (`python -m kgkit ledger baseline`), not the highest CV, with the same seed(s) and folds: `python -m kgkit ledger compare <new> --truth data/train.csv:<target> --folds data/folds.csv:fold`. Judge noise by the paired per-fold differences, not the fold std (fold difficulty cancels). Record the verdict with `python -m kgkit ledger decide <new> keep|discard|inconclusive "<why>" --parent <baseline>`: the accepted decision made last is the baseline (`decide <id> baseline` restores any record); a model kept only as an ensemble member is `keep --member` and leaves the baseline alone. Ideas live in `python -m kgkit backlog`.
4. **Trust CV, verify with LB.** Record every public LB score with `python -m kgkit ledger lb <id> <score>` and watch the CV↔LB correlation. A rising LB with flat CV is overfitting the public split.
5. **No target leakage**: target-derived statistics are computed out-of-fold; scalers/encoders/feature selection are fit inside the fold; no future information in time-series features.
6. **Validate every submission** with `python -m kgkit validate subs/<file>.csv data/sample_submission.csv` before submitting. A wrapper script may do this and submit, but let `kaggle competitions submit` print Kaggle's reply (no `-q`, no redirect): the hook reads the script and logs the submit from that reply; any submit it misses, `python -m kgkit status` adds from Kaggle's list.
7. **Commit code at natural points.** Each record also keeps the exact code it ran from: when the tree has uncommitted
   changes, a snapshot commit under `refs/kg/<id>` (`git_snapshot` in the record; the working tree and the staging
   area are not touched). Never delete `refs/kg/*`: the journey's code links point at them.
8. **Competition Data never goes into git.** Kaggle's rules forbid publishing it, and that covers copies and subsets
   too: rows of `train.csv`, its text, its labels keyed by ID, notebook outputs that print them. Keep such files in
   `data/` (ignored). Derived labels or predictions keyed by the competition's IDs are a judgment call: decide on
   purpose. A file deleted in a later commit is still in history. `python -m kgkit audit-repo` checks every
   branch, the history and what `git add -A` would commit, and whether the GitHub remote is public. Run it before
   making the repo public.
9. **Keep the repo readable: it goes public when the competition ends.**
   - A variant is a flag (or a config file) of the script it varies, never a copy (`train_v2.py`): each record keeps
     its command (`cmd`), so the flag says what changed. A new script only for a new model family or pipeline stage,
     named for what it does.
   - Probes, one-off checks and every log go in `work/` (`> work/logs/<name>.log`). When a probe's result decides
     something, move it to `studies/<name>/` with a short README: the question, the result, the ledger ids it decided.
   - Name the phase when the work changes direction (a new model family, new data, ensembling, the final week):
     `python -m kgkit ledger phase "<name>"`. Decide every record; a sweep at once:
     `python -m kgkit ledger decide 12..20 discard "<why>"`. The journey is told phase by phase from these.

## Commands

- `/kaggle-grandmaster:kg-status` — where we stand
- `/kaggle-grandmaster:kg-experiment <idea>` — run one disciplined experiment
- `/kaggle-grandmaster:kg-grind` — autonomous improvement loop
- `/kaggle-grandmaster:kg-gpu` — train on Kaggle GPUs within the weekly quota (screen, promote, resume)
- `/kaggle-grandmaster:kg-ensemble` — blend the best diverse models
- `/kaggle-grandmaster:kg-submit <file>` — validate, submit, log
- `/kaggle-grandmaster:kg-final` — choose the final submissions
- `/kaggle-grandmaster:kg-postmortem`, then `/kaggle-grandmaster:kg-showcase` — after the deadline: what worked, then
  the repo made public with `solution/` and `journey/`

## Current state

Rewrite this section in place; never append to it. Keep it under ~20 lines: this file loads into every session and
most subagents. Only what the tools can't tell you goes here: the baseline, CV, LB and decisions come from
`python -m kgkit status` and the ledger. The dated narrative (what was tried, day by day) goes in `reports/journal.md`,
which loads only when opened; results go in `python -m kgkit ledger decide` and `python -m kgkit backlog set --result`.

- Plan: endgame. Reference = **0109** = 0052's C-bag recipe (exact-Newton logistic fits at 5 C over 0023's pool) + 3
  public PyTabKit NN members 0106-0108 (megayak RealMLP 8 seeds, yekenot RealMLP, yekenot TabM): CV 0.95251, +7.2u vs
  0052 5/5 (t 3.5), config chosen on the other folds +5.6u, +8.4u without the wide stacks; public 0.95309
  (studies/public_members_scout). Every full-pool stack-recipe "gain" (studies/stack_strategies, 0048-0099) was more
  weight on goodpjw2008 wide_lm, whose OOF is leaky: CV can't certify it, public can't either. Generator = GReaT
  target-first T=0.7.
- Closed directions (within noise of the stack): own target-first LM 0016/0017, AO-ARM 0018/0019, masking/recon
  0010-0015, MLP 0012, GLM-boost 0008/0009, BPE keys 0026/0027, own RealMLP, TabPFN-3.5 context, RTD 0030-0033, level-3
  0035, C/AUC-refine 0028/0029, deep mining 0039-0047, stacking strategies 0048-0099, zero-fraud-zone floor (-30u
  honest), public GBDT/GLM banks (weni, busyaprime), digit CNN, residual booster on 0109 (-4u), own 8-seed TabM 0111
  (+0.2u on 0109; seed 0 alone +1.0u = the top of 8 draws, 0113).
- Saturated families, so no GPU runs: LMs (studies/lm_coverage: a 5th + 6th LM -1.0u; n43 abandoned) and the PyTabKit NNs
  (1 member +6.1u, 3 +7.2u, 6 +7.15u; studies/tabm_seeds). Cross-account LM handoff: `lm_handoff.py links
  <owner>/<kernel>` as the owner, then `make_kernel.py --links` (work/lm_kernels, not in git); pull a private kernel's
  outputs only as its owner.
- Planned finals: **0109 + 0110** (0110 = 50/50 logit-rank of 0109 and wide_lm, CV 0.95257, +4.2u vs 0099 5/5, public
  0.95316). Fallback 0052 + 0099. Pick by nested CV, not public; select on the website (auto-pick = best public).
  0114 = 0109 with our own TabM 0111 in place of 0108 (+0.3u): equivalent, not needed. The gap check cleared 0108
  (0115/0116, studies/tabm_seeds).
- Standing gotchas:
  - sklearn newton-cholesky stops short on the collinear members and its stop depends on the BLAS thread count (+-2.5u per
    fold): refit stacks with the exact Newton solver (`newton` in studies/stack_strategies/stack_strategies.py).
  - Public paired SE for close stack pairs is 3-16u (`ledger compare --public-n 60000`), not the 2.4u once noted.
  - Check every public member's split and stop rule before pooling (sameershaikh27 10-fold, alexchilton scored-fold
    early stop; pytabkit without `stop_epoch` restores the best epoch on the scored fold: read its log). Refit test
    (studies/tabm_seeds): pytabkit TabM at 1 epoch and RealMLP with `stop_epoch` ignore the validation labels; an
    unseen validation category only re-draws the init. All 3 NN members of 0109 are fixed-epoch models.
  - Submit with `python src/submit_ipv4.py subs/<id>.csv "<msg>"` (IPv6 to googleapis is broken); `--poll <ref>` for scores.
  - `kaggle kernels logs` is empty while a GPU session runs: mirror it with `src/kaggle_logstream.py <owner/kernel>`.
  - Foreground Bash > ~6 min gets SIGTERM: background long runs; one CPU-heavy job at a time (12 threads, 15 GB RAM).
  - Competition data is in git history (src/train_rtd.py, studies/tabpfn_context/meta_320k.json): fix before public.
