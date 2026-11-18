# Deep mining: is there a new signal beyond stack 0023? (2026-11-18) — NO

**Question.** Does any information source that the ~110 public/own members of 0023 (nested CV 0.95240) do not
use add ≥ +2e-4 nested CV (4/5 folds up)? The directions covered are row order, near-duplicates, generator
forensics, transductive/neighbour labels, the hard segment, the original data, alternative generator families,
and the public-LB gap. Full write-up: `reports/deep_mining.md`.

**Harness.** `stack_cache.py` caches the exact 0023 member matrix. `dmlib.nested_stack(extra)` refits the 0023
recipe per outer fold (C = 0.03, which 0023's inner CV chose in every fold) with candidate columns appended.
Without extra columns it reproduces 0023's OOF exactly (`check_repro.py`; 16 s per refit). Verdicts use paired
per-fold deltas vs 0023. Caches live in `work/dm/` (ignored). Run every script from the repo root.

| Direction | Script | Result (vs 0023, 1u = 1e-5) | Ledger |
|---|---|---|---|
| Row order / ID neighbourhoods | `probe_roworder.py` | label and residual autocorrelation (lags 1–1000), neighbour windows, train/test feature lag-1 dependence, id mod m: all \|z\| < 2.5 over 20+ tests | — |
| Near-duplicates | `probe_neardup.py` | 0 rows equal another on 23 of 24 columns; multi-value co-occurrence 1.01–1.10× a column-shuffled null (ordinary correlation) | — |
| Class-specific memorization of original rows | `probe_memo.py`, `screen_memo.py` | +1.1u, 2/5 | 0039 discard |
| Forensic row aggregates (decimals, roundness, rarity, typicality) | `screen_forensic.py` | −4.2u, 1/5 (typicality alone AUC 0.83, but already held) | 0040 discard |
| Formatting / range | inline in the report | decimal mix as in the original; 0 values outside the original ranges | — |
| Generator temperature | `probe_temperature.py` | every categorical/bool/low-card column T = 0.68–0.73 with KL → 0; label marginal NOT tempered → GReaT-style, target-first, T = 0.7 | — |
| Hard segment No Auth × CVV 0/1 | `seg_analysis.py`, `screen_seg_stack.py`, `screen_seg_resid.py` | gated stack −1.5u (1/5); family × segment −2.4u; cell intercepts −4.0u; in-segment residual booster stops at 1–13 trees, 0u | 0044 discard |
| Transductive kNN label means (strictly OOF) | `screen_knn.py` | −1.9u, 1/5 | 0041 discard |
| Original-data models (no synthetic labels) | `screen_original.py` | +0.1u (alone 0.927–0.934) | 0042 discard |
| Alternative generator: class-conditional Chow-Liu BN | `screen_chowliu.py` | +0.0u, 3/5 (alone 0.930); cheap probe fails, so no GPU | 0043 discard |
| Public-LB gap | `lb_oracle.py`, `lb_probe_sim*.py` | fixing the 10 lowest-ranked public positives = +655u (#1 is +657u over us); a naive group-testing prober gets +170–230u public, 0u private with 161 probes; the 0.9543–0.9545 band = copies of two board-fitted public notebooks (their own statement) | — |
| Stacking all parts together (user follow-up) | `joint_parts.py` | 18 screen cols −4.9u (P(private gain)=0.24); 7 own near-miss members −0.2u (coin flip, 0.55); all 25 −5.4u (0.27) | 0045–0047 discard |

**Decision.** No new signal. Every probe lands within ±5u of 0023, far inside the 20u ROPE. The generator
is identified as target-first tempered LM sampling, which the public target-first LMs already model. Finals
stay 0023 + 0038 (studies/finals_hedge).
