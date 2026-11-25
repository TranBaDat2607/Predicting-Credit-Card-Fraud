# LM typicality: let the stack trust the LM more on rows the LM knows well (2026-11-25)

**Question.** The stack sees each LM member only as one log-likelihood ratio per row. The same LM also gives the
row's marginal likelihood log q(x), i.e. how typical the row is under the generator's distribution, and no public
LM notebook outputs it. Does giving the stack log q(x) and its interaction with the LM's LLR add to 0109?

**Why (diagnostic, `work/reliability/diag.py`, in-sample, before any stack fit).** n42 LM (member 0103) OOF per-order
scores, rows split into quintiles of log q(x). In each quintile, logistic of y on [z(0109 stack), z(0103)]:

| log q(x) quintile | fraud rate | coef stack | coef 0103 |
|---|---|---|---|
| q0 (least typical) | 0.0345 | +3.14 | +0.04 |
| q1 | 0.0196 | +2.76 | +0.32 |
| q2 | 0.0142 | +2.62 | +0.33 |
| q3 | 0.0099 | +1.47 | +1.28 |
| q4 (most typical) | 0.0054 | +1.40 | +1.27 |

- On typical rows, the LM carries information beyond the stack; on atypical rows, it adds nothing.
- The spread of per-order LLRs, the obvious reliability proxy (for a perfect model log q(x | y) is order-invariant), shows
  no such pattern: coef 0103 +0.25 / -0.03 / +0.25 / +0.20 / +0.26 across its quintiles.
- log q(x) alone: AUC 0.324, i.e. frauds are less typical rows.

**Columns (fixed before any stack fit).** From the n42 LM, 5 fold models, per-order log q(x | y) for both labels:
- `lqx`: log q(x) = log-sum-exp over the two labels (equal weights), mean over orders. OOF: all 10 orders of the fold
  model that did not see the row. Test: mean over the 5 fold models of their mean over 4 orders.
- `lqx_x_0103`: z(0103) * z(lqx), z = Gaussian rank, computed within train and within test separately (no labels).
- 0103 itself, since it is not in 0109's pool.

**Decision (fixed before any result).** `stack_plus.py` onto 0109 with the three columns together. Keep if the mean
gain > 0 with >= 4/5 folds up and >= 2 paired SE; inconclusive if positive but under 2 SE; discard otherwise. 0109 +
0103 alone and each column alone are diagnostics.

## Results

| stack | CV | gain | folds up | paired t | decision |
|---|---|---|---|---|---|
| 0142 = 0109 + 0103 + lqx + lqx_x_0103 (pre-registered) | 0.952494 | -1.45u vs 0109 | 1/5 | -0.67 | **discard** |
| 0141 = 0109 + 0103 alone (diagnostic) | 0.952522 | +1.17u vs 0109 | 4/5 | 1.12 | inconclusive |
| typicality columns (0142 vs 0141) | | -2.62u | 1/5 | -1.63 | |

- The in-sample quintile pattern does not survive cross-fitting. Like the slice and disagreement gating of backlog #40
  (-2 to -115u), letting the stack's LM weight depend on a row property only adds fit noise.
- 0103 alone stays within noise of the stack (+1.17u), as with the other own LMs.
- Train and test log q(x) match (mean -121.62 vs -121.63, sd 3.76 both): no shift.
- Closed: backlog #44.

## Follow-up: the two small-positive members together on 0135 (fixed 11-25, before the run)

0136 (replica LLR, +1.35u on 0135 as 0138) and 0103 (n42 LM, +1.17u on 0109 as 0141) are each positive in 4/5 folds,
under 2 SE. 0143 = 0135 + 0136 + 0103 tests whether together they add more than either alone. It is a selection over
inconclusive members, so it does not replace a final by itself. It joins `kgkit final pick` (E[best of the set] at
the private size) after fold 4 settles the Detective and anywhere members.

**Result.** 0143: CV 0.952574, +1.82u vs 0135 (4/5 folds, paired t 1.08; with seed noise z 0.46, P(better) 0.68);
+0.47u vs 0138 (3/5). Most of it is the replica's. Public resolution for 0143 vs 0135 at n = 60000: gaps under ~1.1e-4
are noise, so a submission cannot test it. Inconclusive; it goes into the final-pick simulation after fold 4.
