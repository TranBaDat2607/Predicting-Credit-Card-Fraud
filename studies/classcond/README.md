# Class-conditional pseudo-likelihood: is the joint signal already in the stack?

**Question.** The EDA (studies/generative_eda, reports/figures/gen_1_conditional_corr.png) shows that columns couple
differently by class. velocity_score vs txn_count_last_24h has Spearman 0.61 for legit rows and 0.53 for fraud;
vs hours_since_last_txn, −0.44 and −0.50; amount_usd vs merchant_risk_score, 0.15 and 0.21. Do GBDT-built class
conditionals P(x_j | x_-j, y) add signal beyond our models?

**Method** (`classcond_probe.py`). For 5 coupled columns: per-class LightGBM conditionals with Gaussian residuals,
giving log-likelihood ratios and per-class residuals. Fitted inside each outer fold, with a half-split cross-fit
for the training rows. Then the paired incremental test of studies/masking.

**Result.** The 5-column pseudo-likelihood alone has OOF AUC 0.728.

| Base | Gain over control booster | Folds up |
|---|---|---|
| GBDT 0008 | +0.00011 | 5/5 |
| stack 0007 | −0.00002 | 3/5 |

The joint signal is real and the single GBDT misses it, but the stack's target-first LMs already hold it.

**Decision.** No GBDT-made generative features. The remaining lever is a better generative model than the public
GPT-2 LMs: see the AO-ARM experiment (S6E10 4th/7th place recipe).
