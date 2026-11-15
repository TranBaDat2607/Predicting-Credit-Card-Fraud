# Does "masking" carry signal on this data?

**Question** (the user's idea, 2026-11-15). Does any form of masking add information beyond our models?
Three readings were tested, each as a feature family:
- **G1, sentinel / clipped / repeated cells:** value == column min / max / mode, round value, log value-count.
- **G2, copied-value mask:** the exact value also occurs in the original 20k-row dataset.
- **G3, masked-feature reconstruction (MLM-style, label-free):** hide each numeric column, predict it from all the
  others (LightGBM, 2-fold cross-fit over train+test), and use the standardised residual and |residual|
  (`src/mask_recon.py`).

**Method** (`probe.py`). A small fixed booster (4 leaves, 300 rounds, no early stopping on the scored fold) starts
from an in-fold calibrated base OOF and boosts on one family. It is compared, paired per fold, with the same booster
on the raw columns (control C0).

**Descriptive.**
- Most "sentinels" are real signal the raw columns already carry: `cvv_retry_count` = 0 (92% of rows, fraud 0.9%)
  and `velocity_score` at its minimum (6.9%, fraud 0.04%).
- 85–100% of values also occur in the original data.
- Reconstruction R²: velocity_score 0.64, txn_count_last_24h 0.51, amount_usd 0.49, merchant_risk_score 0.35,
  hours_since_last_txn 0.17. All other columns are ~0, i.e. generated independently of the rest.

**Result.**

| Gain over control C0 (paired, 5 folds) | on 0004 (single GBDT, CV 0.94965) | on 0007 (stack, CV 0.95233) |
|---|---|---|
| G1 + G2 | +0.00015 (4/5) | +0.00003 |
| G3 reconstruction | +0.00022 (5/5) | +0.00002 (3/5, mixed) |

The full experiment: 0010 = 0008 + G3 in the model (`train_gbdt.py --mask-recon`): CV 0.95030 vs 0.95026,
+3.1e-05, 3/5 folds, t = 0.27. Practically equivalent. **Discarded.**

**Why.** Reconstruction measures how typical a row is under the joint distribution of its columns. Value-level TE
already captures most of that in our single model, and the target-first LMs capture it in the stack.

**Not tested here:** random input masking as a training augmentation (denoising MLP / masked-LM pretraining).
That is a change to the NN/LM members' training, not something EDA can check.

Ledger: 0010 (discard), 0011 (stack check, see the ledger).
