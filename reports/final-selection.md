# Final selection — playground-series-s6e11

The choice of finals is told in `reports/journal.md` (11-17, 11-20, 11-23, 11-25, 11-30) and the studies it cites
(studies/finals_hedge, studies/public_members_scout).

## Outcome (2026-12-01, `kgkit final`)

Selected on Kaggle: **0152** (a stack on our split only) and **0217** (a 50/50 logit-rank hedge of 0216 with goodpjw2008's wide_lm).

| id | CV | public | private |
|---|---:|---:|---:|
| 0152_stack-0135-lm5 | 0.95261 | 0.95323 | **0.94962** (team score) |
| 0217_hedge-0216-widelm | 0.95268 | 0.95327 | 0.94917 |

Rank 41 of 3,769 (silver by Kaggle's progression table). The best private score of any submission was 0216 (0.94966,
ranks 21-26): 4u better, not picked. Every wide_lm hedge lost 42-49u to its parent on private, and the stack without
the hedge carried the team. See reports/postmortem.md.
