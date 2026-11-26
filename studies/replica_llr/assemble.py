"""Assemble replica LLR scores (outputs of kernels/replica_llr) into one member: OOF on the train rows, test predictions.

    python studies/replica_llr/assemble.py --set "data/ext/kout-s6e11-replica-llr-n42/out/n42*.npz" --variant t0.7 \
        --agg lse --name replica_n42_t07 [--preview]
    # several replicas: one --set per replica; their LLRs are averaged per row
    python studies/replica_llr/assemble.py --set "<r42 files>" --set "<r43 files>" ... --name replica_bag3_t07

Each set (a glob of shard files) must cover every train + test row once. The replica never saw a synthetic label, so
the train-row values are honest OOF predictions without folds; the test values come from the same model.
"""
import argparse, glob, os, sys, time

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))

ap = argparse.ArgumentParser()
ap.add_argument("--set", action="append", required=True, help="glob of the shard npz files of one replica")
ap.add_argument("--variant", default="t0.7")
ap.add_argument("--agg", default="lse", choices=["lse", "mean"])
ap.add_argument("--K", type=int, default=0, help="use the first K orders (default: all that every shard has)")
ap.add_argument("--name", required=True)
ap.add_argument("--parent", default="0109_stack-0052-nn3")
ap.add_argument("--notes", default="")
ap.add_argument("--preview", action="store_true")
a = ap.parse_args()
t0 = time.time()
y = pd.read_csv(os.path.join(ROOT, "data/train.csv"), usecols=["is_fraud"]).is_fraud.to_numpy().astype(int)
folds = pd.read_csv(os.path.join(ROOT, "data/folds.csv"))["fold"].to_numpy()
ntr, nte = len(y), len(pd.read_csv(os.path.join(ROOT, "data/sample_submission.csv"), usecols=["id"]))
llrs, Ks = [], []
for pat in a.set:
    runs = []      # "globA+globB": the same replica scored in several runs; their orders are joined per row
    for sub in pat.split("+"):
        files = sorted(glob.glob(sub))
        assert files, sub
        parts = [np.load(f) for f in files]
        K = a.K or min(int(p["K_done"]) for p in parts)
        assert all(int(p["K_done"]) >= K for p in parts), [int(p["K_done"]) for p in parts]
        idx = np.concatenate([p["idx"] for p in parts])
        assert np.array_equal(np.sort(idx), np.arange(ntr + nte)), f"{sub}: rows not covered exactly once"
        full = np.empty((ntr + nte, K, 2))
        full[idx] = np.concatenate([p["ll_" + a.variant][:, :K] for p in parts]).astype(np.float64)
        runs.append(full)
    ll = np.concatenate(runs, 1)
    K = ll.shape[1]
    v = logsumexp(ll[:, :, 1], 1) - logsumexp(ll[:, :, 0], 1) if a.agg == "lse" else (ll[:, :, 1] - ll[:, :, 0]).mean(1)
    llrs.append(v)
    Ks.append(K)
    print(f"{pat}: {len(runs)} run(s), K {K} ({'+'.join(str(r.shape[1]) for r in runs)}), "
          f"train AUC {roc_auc_score(y, v[:ntr]):.5f}")
v = np.mean(llrs, 0)
oof, test = v[:ntr], v[ntr:]
scores = [roc_auc_score(y[folds == k], oof[folds == k]) for k in range(5)]
cv = roc_auc_score(y, oof)
print(f"{a.name}: pooled AUC {cv:.5f}, folds {[round(s, 5) for s in scores]}, test mean {test.mean():.3f} vs train {oof.mean():.3f}")
if a.preview:
    np.save(os.path.join(ROOT, f"work/replica_llr/{a.name}_oof.npy"), oof)
    print("preview: nothing logged")
    sys.exit(0)
from kgkit.experiment import Ledger  # noqa: E402
rec = Ledger().log(
    a.name, cv, fold_scores=scores, model="replica_llr",
    params={"variant": a.variant, "agg": a.agg, "orders": Ks, "replicas": len(a.set), "base": "distilgpt2",
            "format": "natural, fields in a fresh order, label anywhere (GReaT)", "train_rows": "20k original only"},
    features=["all raw columns as GReaT text; no synthetic label used"], notes=a.notes,
    oof=oof, test_pred=test, parent=a.parent, runtime_s=round(time.time() - t0, 1), tags=["replica", "lm", "gpu"])
print("logged", rec["id"])
