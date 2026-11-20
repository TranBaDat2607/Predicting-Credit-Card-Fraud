"""Generator fingerprint: per column, the T minimising KL(syn || norm(orig^(1/T))). A shared T<1 across columns is the
signature of tempered LM sampling (GReaT default T=0.7). Numerics binned on original quantiles."""
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
tr = pd.read_csv("data/train.csv"); og = pd.read_csv("data/original/credit_card_fraud_2026.csv")
cols = [c for c in tr.columns if c not in ("id",)]
def kl(p, q): m = p > 0; return float((p[m] * np.log(p[m] / q[m])).sum())
rows = []
for c in cols:
    if tr[c].nunique() > 40:
        edges = np.unique(np.quantile(og[c], np.linspace(0, 1, 21)))
        ps = np.histogram(tr[c], edges)[0].astype(float); po = np.histogram(og[c], edges)[0].astype(float)
    else:
        cats = sorted(set(tr[c].astype(str)) | set(og[c].astype(str)))
        ps = tr[c].astype(str).value_counts().reindex(cats, fill_value=0).to_numpy(float)
        po = og[c].astype(str).value_counts().reindex(cats, fill_value=0).to_numpy(float)
    ps /= ps.sum(); po = (po + 0.5) / (po + 0.5).sum()
    def f(T):
        q = po ** (1 / T); q /= q.sum(); return kl(ps, q)
    r = minimize_scalar(f, bounds=(0.2, 3), method="bounded")
    rows.append((c, len(ps), kl(ps, po), r.fun, r.x))
d = pd.DataFrame(rows, columns=["col", "bins", "KL_T1", "KL_best", "T_best"]).sort_values("KL_T1", ascending=False)
print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
big = d[d.KL_T1 > 0.005]
print(f"columns with KL>0.005: median T {big.T_best.median():.2f}, KL reduction {1 - big.KL_best.sum()/big.KL_T1.sum():.0%}")
