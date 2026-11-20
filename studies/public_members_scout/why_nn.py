"""Why do the PyTabKit NN members add to 0052, where does their useful part live, and what did the submitted 0109 fit?

    python studies/public_members_scout/why_nn.py > work/logs/why_nn.log     (~3 min CPU)

1. Unique part r of each candidate: OLS residual of its logit-rank z on the 108-member 0052 pool (label-free). The
   stack wants a column along r when sum(r * u) is large, u = y - p0, p0 = 0052's OOF through a 1-D logistic
   calibration: that sum is the log-likelihood gradient at weight 0. z = sum(r u) / sqrt(sum(r^2 p0 (1 - p0))) is a
   diagnostic, not a test.
2. Where the useful part lives: for groupings of the raw view, the part of r that is a function of the grouping
   (r's group mean over the other rows of the group in the same fold, shrunk with 20 pseudo-rows: no label of row i
   reaches it, so its gradient z is valid; groups spanning folds leak through the members' in-fold target
   encodings), its share of r, and the gradient z of that part and of the rest.
3. The all-rows logistic fits that made 0109's test predictions, checked against artifacts/0109: weights by C and
   the effective weights of the C-bag (mean over C of w_C / std of the margin).
"""
import os, sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

ROOT = "/home/nammovuivui/playground-series-s6e11"
for p in ("studies/stack_strategies", "studies/lm_generator"):
    sys.path.insert(0, os.path.join(ROOT, p))
from stack_strategies import CS, newton  # noqa: E402
from probe_member import logit_rank  # noqa: E402

A0 = os.path.join(ROOT, "artifacts")
z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
names = [str(v) for v in z["names"]]
Xo, Xt = z["Xo"].astype(np.float64), z["Xt"].astype(np.float64)
y, folds = z["y"].astype(int), z["folds"]
n = len(y)
NEW = {"0106 megayak RealMLP": "0106_pub-megayak-realmlp8", "0107 yekenot RealMLP": "0107_pub-yekenot-realmlp-ptk",
       "0108 yekenot TabM": "0108_pub-yekenot-tabm-ptk"}
cand = {k: np.load(f"{A0}/{v}/oof.npy").astype(np.float64) for k, v in NEW.items()}
cand["queyrusi digit CNN"] = np.load(os.path.join(ROOT, "data/ext/dl1120/queyrusi-digit-cnn/predictions.npz"),
                                     allow_pickle=False)["oof"].astype(np.float64)

# ---------------------------------------------------------------- 1. unique parts and the gradient along them
Z = (Xo - Xo.mean(0)) / Xo.std(0)
A = np.column_stack([np.ones(n), Z])
G = A.T @ A
s0 = np.load(f"{A0}/0052_strat-full-cbag/oof.npy").astype(np.float64)
p0 = LogisticRegression(C=1e6, max_iter=1000).fit(s0[:, None], y).predict_proba(s0[:, None])[:, 1]
u = y - p0
R = {}
print("1. unique part r = OLS residual on the 108-member 0052 pool; gradient of 0052's log-likelihood along r")
for k, o in cand.items():
    zc = logit_rank(o); zc = (zc - zc.mean()) / zc.std()
    r = zc - A @ np.linalg.solve(G, A.T @ zc)
    R[k] = r
    zs = (r * u).sum() / np.sqrt((r ** 2 * p0 * (1 - p0)).sum())
    print(f"   {k:22s} unique share {r.var():.4f} | gradient z {zs:+6.1f}", flush=True)
del A, G, Z

# ---------------------------------------------------------------- 2. where the useful part lives
tr = pd.read_csv(os.path.join(ROOT, "data/train.csv"), dtype=str)
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"]
code = lambda s: pd.factorize(s)[0]
f = lambda c: tr[c].astype(float)
grp = {}
for c in ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]:
    grp[f"cents {c}"] = ((f(c) * 100).round() % 100).astype(int).to_numpy()
    grp[f"int part {c}"] = code(np.floor(f(c)))
    grp[f"exact {c}"] = code(f(c))
for c in ["velocity_score", "merchant_risk_score"]:
    grp[f"exact {c}"] = code(f(c))
    grp[f"int part {c}"] = code(np.floor(f(c)))
    grp[f"tenths {c}"] = ((f(c) * 10).round() % 10).astype(int).to_numpy()
grp["hours 1000 quantile bins"] = pd.qcut(f("hours_since_last_txn"), 1000, labels=False, duplicates="drop").to_numpy()
grp["merchant_risk 7 quantile bins"] = pd.qcut(f("merchant_risk_score"), 7, labels=False, duplicates="drop").to_numpy()
for c in ["customer_age", "card_age_months", "txn_count_last_24h", "time_of_day_hour", "day_of_week", "cvv_retry_count",
          "prior_disputes"] + CAT + BOOL:
    grp[c] = code(tr[c])
grp["cross merchant_category x card_type x txn_count"] = code(tr["merchant_category"] + "|" + tr["card_type"] + "|"
                                                               + tr["txn_count_last_24h"])
grp["cross merchant_category x customer_age"] = code(tr["merchant_category"] + "|" + tr["customer_age"])
grp["joint of the 5 categoricals + 6 flags"] = code(tr[CAT + BOOL].agg("|".join, axis=1))


def infold_mean(c, v, m0=20.0):
    """mean of v over the other rows of the same group in the same fold (leave-one-out, shrunk with m0 pseudo-rows).
    A fold's member predictions come from models that never saw that fold's labels; across folds they do not (the
    members target-encode hours and two crosses inside their training folds), so groups must not span folds."""
    L = int(c.max()) + 1
    out = np.empty(len(v))
    for k in range(5):
        m = folds == k
        ck, vk = c[m], v[m]
        S, N = np.bincount(ck, vk, L), np.bincount(ck, None, L)
        out[m] = (S[ck] - vk) / (N[ck] - 1 + m0)
    return out


# the part of r that is a function of the grouping (in-fold, leave-one-out) gets its own gradient z: valid, since no
# label of row i reaches it.
w = p0 * (1 - p0)
for k in ["0106 megayak RealMLP", "0108 yekenot TabM"]:
    r = R[k]; tot = (r * u).sum()
    rows = []
    for g, c in grp.items():
        rg = infold_mean(np.asarray(c, dtype=np.int64), r)
        rows.append((g, int(np.max(c)) + 1, (r * rg).sum() / (r * r).sum(),
                     (rg * u).sum() / np.sqrt((rg ** 2 * w).sum()), (rg * u).sum() / tot,
                     ((r - rg) * u).sum() / np.sqrt(((r - rg) ** 2 * w).sum())))
    df = pd.DataFrame(rows, columns=["grouping", "levels", "share of r", "z of that part", "share of gradient",
                                     "z of the rest"])
    print(f"\n2. {k}: the part of its unique part r that is a function of each grouping, and its gradient z "
          f"(total z {tot / np.sqrt((r ** 2 * w).sum()):+.1f})")
    print(df.sort_values("z of that part", ascending=False).head(14).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print("   ...bottom 3 by z:\n" + df.sort_values("z of that part").head(3).to_string(index=False, header=False,
                                                                                          float_format=lambda v: f"{v:+.3f}"))

# ---------------------------------------------------------------- 3. the fits behind the submitted 0109 test file
Xo3 = np.column_stack([Xo] + [logit_rank(cand[k]) for k in NEW])
Xt3 = np.column_stack([Xt] + [logit_rank(np.load(f"{A0}/{v}/test.npy").astype(np.float64)) for v in NEW.values()])
del Xo, Xt
mu3, sd3 = Xo3.mean(0), Xo3.std(0)
Zo3, Zt3 = (Xo3 - mu3) / sd3, (Xt3 - mu3) / sd3
del Xo3, Xt3
nm3 = names + list(NEW)
test, w0, b0, W, Weff = 0.0, None, None, {}, 0.0
for C in sorted(CS):
    w0, b0, it, _ = newton(Zo3, y.astype(np.float64), np.eye(Zo3.shape[1]) / C, None, w0, b0)
    W[C] = w0.copy()
    Weff = Weff + w0 / (Zo3 @ w0).std() / len(CS)
    s = Zt3 @ w0 + b0
    test = test + (s - s.mean()) / s.std()
test = test / len(CS)
ref = np.load(f"{A0}/0109_stack-0052-nn3/test.npy")
print(f"\n3. all-rows logistic fits of 0109 ({Zo3.shape[1]} members, L2, C in {sorted(CS)}): test vs the submitted "
      f"artifacts/0109 Spearman {spearmanr(test, ref)[0]:.8f}, max |diff| {np.abs(test - ref).max():.1e}")
for C in sorted(CS):
    w = W[C]
    print(f"   C {C:<6}: {(w > 0).sum()} positive / {(w < 0).sum()} negative weights, sum |w| {np.abs(w).sum():.2f}")
grp_of = lambda nm: ("new PyTabKit NN (3)" if nm in NEW else "wide stacks (goodpjw2008, 2)" if nm.startswith("ser_wide")
                     else "target-first LMs (4)" if nm.startswith("lm_") else "public s6e11-oof-bank (bank_*)" if nm.startswith("bank_")
                     else "other public")
ae = np.abs(Weff)
share = pd.Series(ae, index=[grp_of(v) for v in nm3]).groupby(level=0).agg(["sum", "count"])
share["share of sum |w_eff|"] = share["sum"] / ae.sum()
print("   effective C-bag weights by group:\n" + share[["count", "share of sum |w_eff|"]].to_string(float_format=lambda v: f"{v:.3f}"))
order = np.argsort(-ae)
print("   top 12 effective weights (w_eff; and w at each C ascending):")
for j in order[:12]:
    print(f"     {nm3[j]:32s} {Weff[j]:+.4f} | " + " ".join(f"{W[C][j]:+.3f}" for C in sorted(CS)))
for k in NEW:
    j = nm3.index(k)
    print(f"     {k:32s} {Weff[j]:+.4f} | " + " ".join(f"{W[C][j]:+.3f}" for C in sorted(CS)) + f"  (rank {int(np.where(order == j)[0][0]) + 1})")
