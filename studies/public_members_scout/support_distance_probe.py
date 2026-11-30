"""Honest check of avazaku's "distance to fraud support" (11-27, public 0.95754 on top of the board-model chain).

The notebook lowers a row's logit by gate(p) * tanh(d / 5), where d is how far the row's merchant_risk_score lies
below the smallest merchant_risk_score among frauds: overall, and among frauds with velocity_score <= c (and among
"clean" frauds: no CVV retry, no prior dispute, the six risk flags off) for c = 2, 4, ..., 14 when >= 20 such frauds
exist. gate = clip((p - 0.06) / 0.04, 0, 1). It is a soft version of the zero-fraud zones (zero_zone_probe.py).

Here the frontier is fitted on the training folds only and applied to the held-out fold, on the OOF of the finals
(0152, 0153), whose OOF holds probit-rank scores: the gate is on the rank quantile, as the leader file the
notebook reads is a uniform rank. Reported: the notebook's own gate and amplitude, then a small grid (read as a sensitivity, not a pick).
"""
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

tr = pd.read_csv("data/train.csv")
y = tr["is_fraud"].to_numpy().astype(int)
folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
flags = ['cvv_retry_count', 'prior_disputes', 'is_new_merchant', 'is_foreign_transaction', 'used_vpn',
         'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
b = lambda c: tr[c].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy() if tr[c].dtype == object \
    else (tr[c].to_numpy() != 0)
clean = ~np.column_stack([b(c) for c in flags]).any(axis=1)
risk, vel = tr["merchant_risk_score"].to_numpy(), tr["velocity_score"].to_numpy()


def frontier(trn, query):
    pos = trn & (y == 1)
    d = np.maximum(risk[pos].min() - risk, 0.0)
    for c in np.arange(2, 16, 2):
        for src, elig in ((pos, vel <= c), (pos & clean, clean & (vel <= c))):
            obs = risk[src & (vel <= c)]
            if len(obs) >= 20:
                d = np.where(elig, np.maximum(d, obs.min() - risk), d)
    return np.where(query, d, 0.0)


dist = np.zeros(len(y))
for k in range(5):
    va = folds == k
    dist[va] = frontier(folds != k, va)[va]
    print(f"fold {k}: held-out rows with d > 0: {(dist[va] > 0).sum():,}, frauds among them {y[va & (dist > 0)].sum()}, "
          f"frauds with d > 1: {y[va & (dist > 1)].sum()}")

for rid in ["0152_stack-0135-lm5", "0153_hedge-0152-widelm"]:
    # the OOF holds probit-rank scores; the notebook's p is a uniform rank (rank - 0.5) / n of its leader file,
    # so the gate is on the rank quantile
    o = (rankdata(np.load(f"artifacts/{rid}/oof.npy")) - 0.5) / len(y)
    print(f"\n{rid}: rank quantile of the d>0 rows: share above 0.06 {(o[dist > 0] > 0.06).mean():.3f}, "
          f"above 0.10 {(o[dist > 0] > 0.10).mean():.3f}; their frauds' quantiles "
          f"{np.sort(o[(dist > 0) & (y == 1)]).round(3).tolist()}")
    for lo, w, amp in [(0.06, 0.04, 1.0), (0.0, 1e-9, 1.0), (0.02, 0.04, 1.0), (0.06, 0.04, 3.0), (0.06, 0.04, 0.3), (0.20, 0.10, 1.0)]:
        g = np.clip((o - lo) / w, 0, 1)
        s = logit(o) - amp * g * np.tanh(dist / 5)
        dd = np.array([(roc_auc_score(y[folds == k], s[folds == k]) - roc_auc_score(y[folds == k], o[folds == k])) * 1e5
                       for k in range(5)])
        tag = " (notebook)" if (lo, w, amp) == (0.06, 0.04, 1.0) else ""
        print(f"  gate p>{lo} ramp {w:g} amp {amp}{tag}: per fold {' '.join(f'{x:+.2f}' for x in dd)}u, "
              f"mean {dd.mean():+.2f} +/- {dd.std(ddof=1) / np.sqrt(5):.2f}u, {(dd > 0).sum()}/5")
