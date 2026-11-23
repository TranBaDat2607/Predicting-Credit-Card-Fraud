# playground-series-s6e11: delta recon 2026-11-23 (what changed since the 11-20 scout)

Scope: only what is new since `studies/public_members_scout` (11-20). Units: 1u = 1e-5 AUC. Numbers are the authors'
claims unless marked **(ours)**. Raw material: `work/logs/scout1123_*.log`, `work/scout1123/`, pulled notebooks in `ref/`.

## Leaderboard (public, 2026-11-23)

2,718 teams. **We are rank 469, 0.95316** (best: 0110). Rank 10: 0.95581, 50: 0.95559, 100: 0.95553, 200: 0.95504,
300: 0.95400, 400: 0.95347, 500: 0.95303. Ranks ~10-150 are a band of public "board model" files (0.9555-0.9556) that
their authors (goodpjw2008, areebbb, davutkursun, malyshevdanil) say are fitted to the public board.

## Discussion

`kgkit discussions sync`: still 23 topics. Only new thread with content: 760703 (davutkursun, 11-20). With everything else
held fixed, XGBoost does best with 2-4 leaves, and every doubling above 4 loses in 5/5 folds. Tuned 64-leaf trees are still 0.0014 below stumps. 84% of
the loss comes from cutting single columns too finely, not from interactions. This agrees with our shallow-tree members; nothing to act on.

## New notebooks

| notebook | public on record | what it does | verdict |
|---|---|---|---|
| davutkursun/s6e11-the-0-9526-wall-who-still-adds-signal | 0.95325 | 92-member honest stack, nested 0.9526; forward selection inside folds: 16-17 members reach the wall; 126 frauds below the stack's median carry 14% of its error and no member flags any of them | independent confirmation of the plateau |
| davutkursun/s6e11-what-worked-what-didn-t-lb-0-9526 (V19-V21) | 0.95342 | nested 0.95271. V20: GBDTs refit on the whole fold-training part (10/9 trees); V18: GPT-2 Storyteller members; V19: zero-fraud zones re-derived with edge margins; V21: key counts | refit covered by endgame six #34; zones tested in the 11-20 scout (-30u); **Storyteller probed below** |
| lucifer19/the-golden-signal-consensus-blend-v22 | 0.95321 | blend of public files, part without OOF | nothing to take |
| davutkursun/s6e11-no-trees-logistic-regression-only | none | LR with hinges and in-fold TE | covered by our GLM members |
| goodpjw2008 / areebbb / davutkursun board models, mzishran, dennis6886, rishabhbafnaiiitd | 0.9555-0.9556 | public-board models | LB-fit, no private value |

## GPT-2 Storyteller members (probed, ours)

Source: mojjeed/gpt-2-storyteller-on-a-tpu-v5e-8 (seed 42, 5 epochs, 16 orders OOF) and
davutkursun/s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep (seed 2027, 8 epochs, 32 orders OOF). This is the S6E10 1st-place recipe:
a GPT-2 replica of the generator pre-trained on the 20k original rows only, fine-tuned target-first per fold, then member =
the mean over field orders of log p(x|fraud) - log p(x|legit).

Provenance (code read, `ref/gpt-2-storyteller-on-a-tpu-v5e-8/`): SKF(5, shuffle, 42) built inside the notebook, and the
val indices it saves match our `data/folds.csv` row for row. The number of epochs is fixed. The per-epoch probe on held-out rows is
logged and never used to pick a model. Test = mean of the 5 fold models.

Probe: `studies/public_members_scout/member_probe.py`, base = the exact 0109 refit (0.0000u), paired DeLong SE.

| member | OOF AUC | fold F (ours / split-7) | closest pool member | gradient z | stack gain on 0109 |
|---|---|---|---|---|---|
| st42 (mojjeed) | 0.95005 | 82 / 0.53 | lm_gpt2_masaya rho 0.983 | +6.45 | +3.37 ± 2.89u (3/5; -0.7 -4.6 +9.9 +6.0 +6.3) |
| st2027 (davutkursun) | 0.95024 | 91 / 0.72 | lm_gpt2_masaya rho 0.982 | +7.30 | +5.81 ± 3.47u (3/5; +10.1 -7.4 +9.1 -0.6 +17.9) |
| both | | | | | +4.77 ± 3.88u (4/5; +5.5 -9.1 +11.1 +1.1 +15.3) |

Correlation of the two runs' unique parts: 0.70. Verdict: positive in expectation, but within noise (t 1.2-1.7). Both
the stack-weight gradient and the gain point the same way. Compare 0109's NN members, which gave +7.2u in 5/5 (t 3.5). Ledger: 0133, 0134 (members), 0135 = 0109 + both: +4.77u, 4/5, paired SE 4.2u (t 1.13), inconclusive. `kgkit final pick` puts 0110 + 0135 at E[best] 0.95260 vs 0.95258 for 0109 + 0110.

Members: `work/scout1123/st{42,2027}_{oof,test}.npy` (built with `studies/storyteller_members/build_storyteller.py`).
