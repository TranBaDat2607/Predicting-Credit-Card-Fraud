"""EDA for the generative-model direction: where does the remaining signal live, and can unlabeled test rows help?

    python studies/generative_eda/analyze.py      # figures -> reports/figures/gen_*.png, numbers -> stdout

1. Class-conditional dependence: Spearman correlations between numeric columns within y=0 and within y=1.
   Different structure per class is information that per-feature models (value TE, GLM, shallow GBDT) use only
   partly, and that a joint model of P(x | y) can use fully.
2. Interaction signal measured directly: in-fold AUC of an additive model (per-feature binned log-odds,
   naive-Bayes style) vs the GBDT 0008 vs the public generative LMs.
3. Disagreement: GBDT 0008 vs a public target-first LM. Fraud rate by their rank difference: who is right when
   they disagree?
4. Where the stack loses AUC: per-segment AUC and fraud counts of 0007 (cvv_retry_count x auth_method).
5. Unlabeled test rows: train vs test marginals (adversarial AUC 0.4985 already) - they are the same population,
   so label-free pretraining on train + test is valid extra data for a generative model.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import logit  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"]
tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")
y = tr["is_fraud"].to_numpy().astype(int)
folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()


def lr_(v):
    return logit((rankdata(v) - 0.5) / len(v))


# ---------------------------------------------------------------- 1. class-conditional dependence
c0 = tr.loc[y == 0, NUM].corr("spearman")
c1 = tr.loc[y == 1, NUM].corr("spearman")
fig, ax = plt.subplots(1, 3, figsize=(19, 6))
for a, m, t in zip(ax, [c0, c1, c1 - c0], ["legit (y=0)", "fraud (y=1)", "fraud minus legit"]):
    lim = 1 if "minus" not in t else np.abs((c1 - c0).to_numpy()).max()
    im = a.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim)
    a.set_xticks(range(len(NUM)), NUM, rotation=90, fontsize=8)
    a.set_yticks(range(len(NUM)), NUM, fontsize=8)
    a.set_title(f"Spearman correlation, {t}")
    plt.colorbar(im, ax=a, fraction=0.046)
plt.tight_layout()
plt.savefig(FIG / "gen_1_conditional_corr.png", dpi=110)
plt.close()
d = (c1 - c0).abs().where(np.triu(np.ones(c0.shape, bool), 1)).stack().sort_values(ascending=False)
print("1. largest class differences in pairwise Spearman correlation (|fraud - legit|):")
for (a, b), v in d.head(8).items():
    print(f"   {a:22s} x {b:22s}: legit {c0.loc[a, b]:+.3f}  fraud {c1.loc[a, b]:+.3f}  diff {v:.3f}")

# ---------------------------------------------------------------- 2. additive vs joint models
def additive_oof():
    """Naive-Bayes-style additive score: sum over features of in-fold binned log-odds (20 quantile bins/levels)."""
    oof = np.zeros(len(tr))
    cols = NUM + CAT + BOOL
    keys = {}
    for c in cols:
        x = tr[c]
        if c in NUM and x.nunique() > 20:
            keys[c] = pd.qcut(x.rank(method="first"), 20, labels=False).to_numpy()
        else:
            keys[c] = x.astype(str).to_numpy()
    for k in range(5):
        trn, va = folds != k, folds == k
        prior = y[trn].mean()
        s = np.full(va.sum(), 0.0)
        for c in cols:
            g = pd.DataFrame({"k": keys[c][trn], "y": y[trn]}).groupby("k")["y"].agg(["sum", "count"])
            rate = (g["sum"] + 10 * prior) / (g["count"] + 10)
            r = pd.Series(keys[c][va]).map(rate).fillna(prior).to_numpy()
            s += np.log(r / (1 - r)) - np.log(prior / (1 - prior))
        oof[va] = s
    return oof


EXT = Path("data/ext")
members = {
    "additive (naive-Bayes bins)": additive_oof(),
    "GBDT 0008 (GLM-boost + value TE)": np.load("artifacts/0008_lgbm-glmboost-valuete/oof.npy"),
    "LM megayak (target-first GPT-2)": np.load(EXT / "s6e11-target-first-lm/lm_oof.npy"),
    "LM s2026 (target-first GPT-2)": np.load(EXT / "s6e11-target-first-gpt2-seed-2026/gpt2_s2026_oof_5fold.npy"),
    "LM ours s11": np.load("artifacts/0016_lm-tf-s11/oof.npy"),
    "stack 0007": np.load("artifacts/0007_stack-pub-all/oof.npy"),
}
print("\n2. OOF AUC by model family (same folds):")
aucs = {}
for n, v in members.items():
    aucs[n] = [roc_auc_score(y[folds == k], v[folds == k]) for k in range(5)]
    print(f"   {n:36s} {roc_auc_score(y, v):.5f}  folds " + " ".join(f"{a:.5f}" for a in aucs[n]))
fig, ax = plt.subplots(figsize=(10, 4.5))
names = list(members)
for i, n in enumerate(names):
    ax.plot(range(5), aucs[n], marker="o", label=f"{n} ({roc_auc_score(y, members[n]):.4f})")
ax.set_xticks(range(5), [f"fold {k}" for k in range(5)])
ax.set_ylabel("AUC")
ax.set_title("Per-fold AUC by model family: fold difficulty is shared, the gaps between families are stable")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "gen_2_family_auc.png", dpi=110)
plt.close()

# ---------------------------------------------------------------- 3. disagreement GBDT vs LM
g, l = lr_(members["GBDT 0008 (GLM-boost + value TE)"]), lr_(members["LM megayak (target-first GPT-2)"])
avg = (g + l) / 2
diff = l - g
top = avg > np.quantile(avg, 0.80)      # where the AUC is decided: the riskier fifth of rows holds most frauds
bins = pd.qcut(diff[top], 10, labels=False)
fr = pd.Series(y[top]).groupby(bins).mean()
cnt = pd.Series(y[top]).groupby(bins).size()
print(f"\n3. Riskiest 20% of rows ({top.sum()} rows, {y[top].sum()} frauds = {y[top].sum() / y.sum():.0%} of all).")
print("   fraud rate by decile of (LM rank - GBDT rank) (low = GBDT ranks higher, high = LM ranks higher)")
print("   " + " ".join(f"{v:.4f}" for v in fr))
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
h = ax[0].hexbin(g, l, C=y, reduce_C_function=np.mean, gridsize=60, cmap="magma", vmax=0.2, mincnt=20)
ax[0].set_xlabel("GBDT 0008 logit-rank")
ax[0].set_ylabel("LM (megayak) logit-rank")
ax[0].set_title(f"Fraud rate per cell; Spearman {pd.Series(g).corr(pd.Series(l), method='spearman'):.3f}")
plt.colorbar(h, ax=ax[0], label="fraud rate")
ax[1].bar(range(10), fr.to_numpy(), color="#2a78d6")
ax[1].set_xlabel("decile of (LM rank - GBDT rank), riskiest 20% of rows")
ax[1].set_ylabel("fraud rate")
ax[1].set_title("Fraud peaks where they agree; each side alone catches some (LM side a bit more)")
plt.tight_layout()
plt.savefig(FIG / "gen_3_lm_vs_gbdt.png", dpi=110)
plt.close()

# ---------------------------------------------------------------- 4. where the stack loses AUC
s = members["stack 0007"]
seg = tr["auth_method"].astype(str) + " | cvv=" + tr["cvv_retry_count"].astype(str)
rows = []
for k, idx in seg.groupby(seg).groups.items():
    idx = np.asarray(idx)
    if y[idx].sum() >= 30 and (y[idx] == 0).sum() >= 30:
        rows.append((k, len(idx), int(y[idx].sum()), y[idx].mean(), roc_auc_score(y[idx], s[idx])))
sg = pd.DataFrame(rows, columns=["segment", "rows", "frauds", "rate", "auc_within"]).sort_values("frauds",
                                                                                                 ascending=False)
print("\n4. Stack 0007 within-segment AUC (auth_method x cvv_retry_count, segments with >= 30 frauds):")
print(sg.head(12).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(sg["rate"], sg["auc_within"], s=sg["frauds"] / 4, alpha=0.6, color="#eb6834")
for _, r in sg.head(8).iterrows():
    ax.annotate(r["segment"], (r["rate"], r["auc_within"]), fontsize=7)
ax.set_xscale("log")
ax.set_xlabel("fraud rate of the segment (log)")
ax.set_ylabel("stack AUC inside the segment")
ax.set_title("Where the stack loses AUC: bubble size = frauds in the segment")
plt.tight_layout()
plt.savefig(FIG / "gen_4_segment_auc.png", dpi=110)
plt.close()

# ---------------------------------------------------------------- 5. train vs test marginals
fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for a, c in zip(ax.ravel(), ["amount_usd", "velocity_score", "merchant_risk_score", "hours_since_last_txn",
                             "account_balance_usd", "distance_from_home_km"]):
    lo, hi = np.quantile(tr[c], [0.001, 0.995])
    b = np.linspace(lo, hi, 80)
    a.hist(tr[c].clip(lo, hi), bins=b, density=True, alpha=0.5, label="train", color="#2a78d6")
    a.hist(te[c].clip(lo, hi), bins=b, density=True, alpha=0.5, label="test", color="#eb6834")
    a.set_title(c)
ax[0, 0].legend()
fig.suptitle("Train vs test marginals (adversarial AUC 0.4985): one population, so 300k unlabeled test rows are "
             "usable for label-free pretraining")
plt.tight_layout()
plt.savefig(FIG / "gen_5_train_test.png", dpi=100)
plt.close()
print("\nfigures:", ", ".join(sorted(p.name for p in FIG.glob("gen_*.png"))))
