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

- Plan: endgame, finals fixed. Reference = **0109** = 0052's C-bag recipe (exact-Newton logistic fits at 5 C over 0023's
  pool) + public PyTabKit NN members 0106-0108: CV 0.95251, +7.2u vs 0052 5/5, public 0.95309
  (studies/public_members_scout). Full-pool stack-recipe "gains" (0048-0099) were weight on the leaky wide_lm.
- Finals: **0152 + 0217**, confirmed on Kaggle 11-30 (`kgkit final`; before: 0152 + 0153). 0152 = 0135 + five LM-family members (replica
  0136, n42 LM 0103, Detective 0146, anywhere LM 0147/0148): CV 0.952613, +6.0u vs 0135, public 0.95323.
  0153 = 0110's hedge recipe on 0152 (50/50 logit-rank with wide_lm): CV 0.95266, +8.5u vs 0110, public 0.95328.
  Previous finals 0135 + 0110. CV + public combined: 0152 vs 0135 +2.9u (P 0.75), 0153 vs 0110 +9.4u (P 0.99).
- 11-30 last recon (studies/public_members_scout): sametsssx clean-50 bank (ledger 0166-0215, our split) -> **0216** =
  0152 + 50, CV 0.952644 (+3.8u 5/5, seed-7 +4.6u, P 0.75); **0217** = hedge recipe on 0216, CV 0.95268 (+2.7u vs 0153).
  Public 0216 0.95319, 0217 0.95327. Audit: no leak, honest gain ~+1-3u. User picked 0152 + 0217 (mixed hedge).
- Semi-supervised anywhere LM (backlog #51, 11-26): inconclusive, not pooled. 0152 + its two readouts (0163/0164) =
  0165, +0.27u, 4/5, t 0.42 (studies/detective). No runs in flight; nothing left in the backlog.
- Everything else is closed. Within noise of 0152: replica bag/top-50/per-field, typicality, public banks of 11-23
  (xiffly/next2060/bizziberri) and 11-25 (kiza123123 incl. FM/DCNv2, adilshamim8: all 23 -3.3u). Finals' additions hold
  on an outer seed-7 split (studies/finals_hedge). Earlier within noise: own LMs, AO-ARM, masking/recon, MLP, GLM-boost,
  BPE keys, TabPFN/TabICL/TabH2O, RTD, level-3, C/AUC-refine, stacking strategies 0048-0099, zero-fraud floor, digit
  CNN, residual booster, own TabM, endgame six (studies/endgame_six), Storyteller 0133/0134 -> 0135.
- Standing gotchas:
  - Anything fitted on the stack's OOF values inside a fold (a student, a model on OOF neighbours) leaks through the 5
    pool members built on other splits (wide stacks, sadam v6 xgb/lgb, slimypunk TabPFN; fold signature F <= 5): the
    0109 student beat its teacher by +136u. Use a teacher of our-split members only (studies/endgame_six/clean_teacher.py).
  - Exact Newton for stack refits (sklearn newton-cholesky stops short, BLAS-thread dependent). Public paired SE for
    close stack pairs 3-16u (`ledger compare --public-n 60000`).
  - Check a public member's split and stop rule before pooling (pytabkit without `stop_epoch` picks its epoch on the
    scored fold); 0026-style GBDTs stopped on the scored fold (+28u): use `train_gbdt.py --es-inner 0.1`.
  - Submit with `python src/submit_ipv4.py` (IPv6 broken); mirror GPU logs with `src/kaggle_logstream.py`.
  - Foreground Bash > ~6 min gets SIGTERM; keep local threads <= 12 (two 8-thread torch jobs stall ~6x).
  - audit-repo's 5 LEAK flags are false positives (11-26): our own scripts and a run-metadata JSON, copied back into
    data/ext/kout-*/ by gpu collect (plugin issue #150). No history rewrite; before going public, re-run it and check each flag.
