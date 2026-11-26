"""Per-field replica LLR member (pre-registered in studies/replica_llr/README.md, "Per-field replica LLR").

    python studies/replica_llr/field_member.py --set "data/ext/kout-s6e11-replica-field/out/f42*.npz" \
        --name replica_field_glm --parent 0152_stack-0135-lm5 [--preview]

Input: shard npz files of `src/score_replica.py --per-field` covering every train + test row once. pf_t<T> holds each
field's log-likelihood under (False, True), summed over K_done orders. Per-field LLR = (True - False) / K_done.
Member: an L2 logistic regression (C fixed) over the standardized per-field LLRs, fitted on the 4 training folds of
the frozen split and scored on the held-out fold; test = mean of the 5 fold models' logits. The replica saw no
synthetic label, so the only label use is the in-fold fit.
"""
import argparse, glob, os, sys, time

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))

ap = argparse.ArgumentParser()
ap.add_argument("--set", required=True, help="glob of the shard npz files")
ap.add_argument("--temp", default="0.7")
ap.add_argument("--C", type=float, default=1.0)
ap.add_argument("--name", required=True)
ap.add_argument("--parent", default="0152_stack-0135-lm5")
ap.add_argument("--notes", default="")
ap.add_argument("--preview", action="store_true")
a = ap.parse_args()
t0 = time.time()
y = pd.read_csv(os.path.join(ROOT, "data/train.csv"), usecols=["is_fraud"]).is_fraud.to_numpy().astype(int)
folds = pd.read_csv(os.path.join(ROOT, "data/folds.csv"))["fold"].to_numpy()
ntr = len(y)
nte = len(pd.read_csv(os.path.join(ROOT, "data/sample_submission.csv"), usecols=["id"]))
cols = pd.read_csv(os.path.join(ROOT, "data/train.csv"), nrows=1).columns
files = sorted(glob.glob(a.set))
assert files, a.set
parts = [np.load(f) for f in files]
K = min(int(p["K_done"]) for p in parts)
assert all(int(p["K_done"]) == K for p in parts), [int(p["K_done"]) for p in parts]
idx = np.concatenate([p["idx"] for p in parts])
assert np.array_equal(np.sort(idx), np.arange(ntr + nte)), "rows not covered exactly once"
key = "t" + a.temp
pf = np.empty((ntr + nte, 2, parts[0]["pf_" + key].shape[2]))
pf[idx] = np.concatenate([p["pf_" + key] for p in parts]).astype(np.float64) / K
ll = np.empty((ntr + nte, K, 2))
ll[idx] = np.concatenate([p["ll_" + key][:, :K] for p in parts]).astype(np.float64)
F = pf[:, 1] - pf[:, 0]                                         # [n, NC] per-field LLR, mean over orders
tot_mean = (ll[:, :, 1] - ll[:, :, 0]).mean(1)                  # = F.sum(1)
tot_lse = logsumexp(ll[:, :, 1], 1) - logsumexp(ll[:, :, 0], 1)
# the fields leave out only the END token: log q(END | ...) is ~0 after the 24th field on almost every row
end = np.abs(pf.sum(2) - ll.mean(1))                            # [n, 2], per label, mean over orders
assert np.median(end) < 1e-3 and np.quantile(end, 0.99) < 1e-2, np.quantile(end, [0.5, 0.99])
print(f"END token (left out of the fields): |log q| median {np.median(end):.1e}, 99.9% {np.quantile(end, 0.999):.1e}, "
      f"max {end.max():.2f}; END-LLR AUC alone {roc_auc_score(y, (tot_mean - F.sum(1))[:ntr]):.4f}", flush=True)
NC = F.shape[1]
names = [c for c in cols if c not in ("id", "is_fraud")]
names = names if len(names) == NC else [f"f{j}" for j in range(NC)]
print(f"{len(files)} shards, K {K}, {NC} fields; total LLR AUC on train rows: mean over orders "
      f"{roc_auc_score(y, tot_mean[:ntr]):.5f}, LSE {roc_auc_score(y, tot_lse[:ntr]):.5f}", flush=True)
single = sorted(((roc_auc_score(y, F[:ntr, j]), names[j]) for j in range(NC)), reverse=True)
print("per-field AUC alone (top 8):", ", ".join(f"{n} {s:.4f}" for s, n in single[:8]), flush=True)

oof, test, coefs = np.zeros(ntr), np.zeros(nte), []
Ftr, Fte = F[:ntr], F[ntr:]
for k in range(5):
    tr, va = folds != k, folds == k
    mu, sd = Ftr[tr].mean(0), Ftr[tr].std(0) + 1e-12
    m = LogisticRegression(C=a.C, max_iter=2000).fit((Ftr[tr] - mu) / sd, y[tr])
    oof[va] = m.decision_function((Ftr[va] - mu) / sd)
    test += m.decision_function((Fte - mu) / sd) / 5
    coefs.append(m.coef_[0] / sd)                               # weight per unit of field LLR
scores = [roc_auc_score(y[folds == k], oof[folds == k]) for k in range(5)]
cv = roc_auc_score(y, oof)
ref = [roc_auc_score(y[folds == k], tot_mean[:ntr][folds == k]) for k in range(5)]
print(f"{a.name}: pooled AUC {cv:.5f} (total LLR, same orders: {roc_auc_score(y, tot_mean[:ntr]):.5f}), folds "
      f"{[round(s, 5) for s in scores]} vs total {[round(s, 5) for s in ref]}", flush=True)
cm = np.mean(coefs, 0)
order = np.argsort(cm)
print("fold-mean weight per unit of field LLR (an unweighted sum = equal weights):\n  " + ", ".join(
    f"{names[j]} {cm[j]:+.3f}" for j in order[::-1]), flush=True)
if a.preview:
    os.makedirs(os.path.join(ROOT, "work/replica_field"), exist_ok=True)
    np.save(os.path.join(ROOT, "work/replica_field/field_llr_train.npy"), Ftr.astype(np.float32))
    np.save(os.path.join(ROOT, "work/replica_field/field_glm_oof.npy"), oof)
    print("preview: nothing logged; per-field train matrix in work/replica_field/field_llr_train.npy")
    sys.exit(0)
from kgkit.experiment import Ledger  # noqa: E402
rec = Ledger().log(
    a.name, cv, fold_scores=scores, model="replica_field_glm",
    params={"temp": float(a.temp), "orders": K, "C": a.C, "fields": NC, "base": "distilgpt2 replica r42",
            "fit": "L2 logistic on standardized per-field LLRs, in-fold"},
    features=[f"per-field replica LLR: {n}" for n in names], notes=a.notes,
    oof=oof, test_pred=test, parent=a.parent, runtime_s=round(time.time() - t0, 1), tags=["replica", "lm", "gpu"])
print("logged", rec["id"])
