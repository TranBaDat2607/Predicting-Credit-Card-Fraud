"""Do synthetic rows copy several fields from one original row? (multi-field near-duplicates)

For pairs of high-cardinality columns, count train rows whose (a, b) value pair occurs in the same original row,
against the count expected if the two values were drawn independently (shuffle b within the original data).
If pairs co-occur far above chance, the original row's label may carry signal: report the fraud rate of matched
train rows split by the matched original row's label, and its AUC gain over the stack on matched rows.
"""
import itertools
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

tr = pd.read_csv("data/train.csv"); og = pd.read_csv("data/original/credit_card_fraud_2026.csv")
print("original rows", len(og), "fraud rate", og["is_fraud"].mean().round(4), "| train fraud", tr["is_fraud"].mean().round(4))
HC = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score",
      "merchant_risk_score"]
rng = np.random.default_rng(0)
for a, b in itertools.combinations(HC, 2):
    key = lambda d, bb: pd.Series(list(zip(np.round(d[a] * 100).astype(np.int64), np.round(bb * 100).astype(np.int64))))
    real = set(key(og, og[b]))
    shuf = set(key(og, rng.permutation(og[b].to_numpy())))
    kt = key(tr, tr[b])
    m_real, m_shuf = kt.isin(real).mean(), kt.isin(shuf).mean()
    print(f"{a:22s} x {b:22s}: train rows with the pair in one original row {m_real:.5f} vs shuffled {m_shuf:.5f}"
          f"  ratio {m_real / max(m_shuf, 1e-9):.2f}")
