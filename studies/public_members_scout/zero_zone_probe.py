"""Honest check of wenimohamed's zero-fraud zones: re-derive every threshold on the training folds only, apply to the
held-out fold, count its frauds and measure the floor's AUC gain on 0052 / 0099 OOF.

Zone shapes (from the notebook): Z1 mrs < a; Z2 vel <= t & mrs < m; Z3 clean & vel <= t & mrs < m;
Z4 clean & vel <= t & mrs < m (a second clean rectangle). Per fold: a = min training-fold fraud mrs; for Z2-Z4 the
vel threshold t is chosen on the training folds as the one giving the largest zero-fraud rectangle (Z4: the largest
with t above Z3's), m = min training-fold fraud mrs inside the vel (and clean) condition.
"""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

tr = pd.read_csv("data/train.csv")
y = tr["is_fraud"].to_numpy().astype(int)
folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
b = lambda c: tr[c].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
mrs, vel = tr["merchant_risk_score"].to_numpy(), tr["velocity_score"].to_numpy()
clean = ((tr["cvv_retry_count"].to_numpy() == 0) & (tr["prior_disputes"].to_numpy() == 0) & ~b("is_new_merchant") &
         ~b("is_foreign_transaction") & ~b("used_vpn") & ~b("ip_country_mismatch") & ~b("billing_shipping_mismatch") &
         ~b("is_ai_generated_scam_attempt"))
U = lambda v: (rankdata(v) - 0.5) / len(v)


def rect(trn, cond, tgrid, t_min=-np.inf):
    """largest zero-fraud rectangle {cond & vel <= t & mrs < m(t)} on the training rows; returns (t, m, size)."""
    best = (None, None, -1)
    for t in tgrid:
        if t <= t_min:
            continue
        inside = trn & cond & (vel <= t)
        fr = inside & (y == 1)
        m = mrs[fr].min() if fr.any() else np.inf
        size = int((inside & (mrs < m)).sum())
        if size > best[2]:
            best = (t, m, size)
    return best


tgrid = np.unique(np.round(vel, 1))
tgrid = tgrid[(tgrid >= 1) & (tgrid <= 15)]
zones = np.zeros(len(y), dtype=np.int8)   # 0 active, 1 = z34, 2 = z12 (held-out fold rows only)
for k in range(5):
    trn, va = folds != k, folds == k
    a = mrs[trn & (y == 1)].min()
    t2, m2, _ = rect(trn, np.ones(len(y), bool), tgrid)
    t3, m3, _ = rect(trn, clean, tgrid)
    t4, m4, _ = rect(trn, clean, tgrid, t_min=t3)
    z12 = (mrs < a) | ((vel <= t2) & (mrs < m2))
    z34 = ((clean & (vel <= t3) & (mrs < m3)) | (clean & (vel <= t4) & (mrs < m4))) & ~z12
    zones[va & z34] = 1; zones[va & z12] = 2
    print(f"fold {k}: Z1 mrs<{a:.2f}; Z2 vel<={t2} mrs<{m2:.2f}; Z3 clean vel<={t3} mrs<{m3:.2f}; "
          f"Z4 clean vel<={t4} mrs<{m4:.2f} | held-out: z12 {(va & z12).sum()} rows / {y[va & z12].sum()} frauds, "
          f"z34 {(va & z34).sum()} / {y[va & z34].sum()}")

for rid in ["0052_strat-full-cbag", "0099_hedge-cbag-widelm"]:
    o = np.load(f"artifacts/{rid}/oof.npy").astype(np.float64)
    d = []
    for k in range(5):
        m = folds == k
        ok, zk = o[m], zones[m]
        post = np.where(zk == 0, U(ok), np.where(zk == 1, U(ok) - 1.5, U(ok) - 3.0))
        d.append((roc_auc_score(y[m], post) - roc_auc_score(y[m], ok)) * 1e5)
    print(f"{rid}: honest floor gain per fold " + " ".join(f"{x:+.2f}" for x in d) + f"u, mean {np.mean(d):+.2f}u")

print("\nvariant: the author's vel thresholds (4.1, 4.1, 6.0) kept, only the mrs cutoffs re-derived on the training folds")
zones2 = np.zeros(len(y), dtype=np.int8)
for k in range(5):
    trn, va = folds != k, folds == k
    def mcut(cond):
        fr = trn & cond & (y == 1)
        return mrs[fr].min()
    a = mcut(np.ones(len(y), bool)); m2 = mcut(vel <= 4.1); m3 = mcut(clean & (vel <= 4.1)); m4 = mcut(clean & (vel <= 6.0))
    z12 = (mrs < a) | ((vel <= 4.1) & (mrs < m2))
    z34 = ((clean & (vel <= 4.1) & (mrs < m3)) | (clean & (vel <= 6.0) & (mrs < m4))) & ~z12
    zones2[va & z34] = 1; zones2[va & z12] = 2
    fz = np.flatnonzero(va & (z12 | z34) & (y == 1))
    print(f"fold {k}: cutoffs {a:.2f} {m2:.2f} {m3:.2f} {m4:.2f} | held-out zone rows {(va & (z12 | z34)).sum()}, "
          f"frauds {len(fz)}" + (f" at mrs {mrs[fz].round(2).tolist()} vel {vel[fz].round(2).tolist()}" if len(fz) else ""))
o = np.load("artifacts/0052_strat-full-cbag/oof.npy").astype(np.float64)
d = []
for k in range(5):
    m = folds == k
    ok, zk = o[m], zones2[m]
    post = np.where(zk == 0, U(ok), np.where(zk == 1, U(ok) - 1.5, U(ok) - 3.0))
    d.append((roc_auc_score(y[m], post) - roc_auc_score(y[m], ok)) * 1e5)
    fr = np.flatnonzero((zk > 0) & (y[m] == 1))
    if len(fr):
        neg = np.sort(ok[y[m] == 0]); q = np.searchsorted(neg, ok[fr]) / len(neg)
        print(f"   fold {k}: 0052 rank of the zone frauds among negatives (quantile) {q.round(3).tolist()}")
print("0052 floor gain, author's vel thresholds: " + " ".join(f"{x:+.2f}" for x in d) + f"u, mean {np.mean(d):+.2f}u")
