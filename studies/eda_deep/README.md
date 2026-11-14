# Deep EDA: where the signal beyond a plain GBDT lives

**Question.** What structure in the data can lift a 4-leaf LightGBM (0003, CV 0.94770) towards the ~0.9527 OOF
of the strongest self-built public solutions?

**Result** (details in `reports/eda.md`, "Deep EDA"):
- No leak, no drift (adversarial AUC 0.4985, AUC(id) 0.4985).
- The signal is nearly additive: a depth-1 GAM is within 0.0003–0.0006 of 4-leaf trees.
- Value-level target encoding is the lever. On 2 folds with nested TE: digit-prefix TE +0.00126, exact-value TE
  +0.00111, all value features +0.00205 vs raw. Original-data lookups ~0. Value counts +0.0002.
- Lowest-ranked frauds look fully legitimate (irreducible noise). The AUC is lost inside the high-risk segments.

**Decided.** Backlog re-ranked: #1 (value TE) prob 0.9; #5 GAM and #11 class-conditional density added/raised;
#6 original lookups and #4 pairwise TE lowered. These are screens, not ledger records: the full 5-fold runs go
through /kg-experiment with 0003_lgbm-leaves4 as parent.

Run: `python studies/eda_deep/analyze.py`, `python studies/eda_deep/screen_value_signal.py` (needs
`data/original/credit_card_fraud_2026.csv`, from `kaggle datasets download -d uditjain13/credit-card-fraud-detection-2026`).
