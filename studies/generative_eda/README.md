# Generative EDA: where the remaining signal lives

`analyze.py` makes reports/figures/gen_1..5_*.png.

1. Class-conditional dependence (gen_1): a few column pairs couple differently by class. velocity_score vs
   txn_count is 0.61 for legit rows and 0.53 for fraud; vs hours, −0.44 and −0.50; amount vs merchant_risk_score,
   0.15 and 0.21. This is joint structure that per-feature models only partly use.
2. Families (gen_2): additive binned naive-Bayes 0.934, GBDT 0008 0.950, public target-first LMs 0.9501–0.9504,
   our LM s11 0.9491, stack 0007 0.9523. The fold gaps between families are stable.
3. GBDT vs LM (gen_3): Spearman 0.959. Among the riskiest 20% of rows (92% of frauds), fraud peaks where the two
   agree. Each model catches frauds the other misses, the LM a bit more: complementary, hence the stack gain.
4. Within-segment AUC of the stack (gen_4) is only 0.905–0.93 inside auth_method × cvv_retry_count segments.
   The headline 0.952 comes largely from separating segments. Most frauds sit in "No Authentication" with
   cvv 0/1 (4k frauds, within-segment AUC 0.906–0.913).
5. Train and test marginals match (gen_5, adversarial AUC 0.4985), so the 300k unlabeled test rows are valid
   label-free pretraining data for a generative model.

Sources for the direction: Kaggle S6E10 solution write-ups (1st: target-first GPT-2; 4th: AO-ARM any-order
transformer with pretraining on all rows; 7th: bagged long-trained generative transformer; 29th: honest NN OOF,
strongly regularised LR stack).
