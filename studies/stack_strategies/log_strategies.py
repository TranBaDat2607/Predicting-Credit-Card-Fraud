"""Log every stacking-strategy run (both pools, plus the pre-registered meta-averages) to the ledger, and write
submission files for the full-pool C-bag and best1 (wide_lm alone). Run from the repo root with PYTHONPATH=$KGKIT_HOME."""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["KGKIT_HOME"]); sys.path.insert(0, "studies/stack_strategies")
from kgkit.experiment import Ledger
from sklearn.metrics import roc_auc_score
from strat_analyze import paired, row, zfold, REF, y, folds

DESC = {
    "base": "0023 recipe solved exactly (damped Newton) instead of sklearn newton-cholesky",
    "foldrank": "logit-rank within each fold instead of the global rank", "gauss": "probit of the rank instead of logit",
    "rank": "uniform rank", "raw": "member's own logit/score scale", "two_views": "logit-rank + rank per member (2k cols)",
    "shrink_mean": "L2 toward the common weight", "shrink_family": "L2 toward the member's family weight",
    "anchor_widelm": "wide_lm weight unpenalized", "balanced": "class-balanced logistic loss",
    "nonneg": "weights >= 0 (projected Newton, KKT-checked)", "family_only": "one weight per family (family means)",
    "mean_all": "plain average of all members", "cbag": "equal average of the fits at all 5 C of 0023's grid (no C choice)",
    "lda": "shrinkage LDA", "ridge": "least squares on the labels (inner-CV alpha)",
    "pca": "logistic on the top-k principal components (inner-CV k)",
    "prune_dups": "drop near-duplicates (inner-CV corr threshold), then logistic",
    "hill": "Caruana hill climbing with replacement (best prefix)", "resid_gbdt": "LightGBM boosting from the exact base margin",
    "best1": "single best member by training AUC", "gauss_cbag": "C-bag on the probit view",
    "hier": "two-level stack: per-family logistic, then logistic over the families",
    "M1_views": "pre-registered equal average of base+raw+gauss+two_views", "M2_metas": "pre-registered equal average of base+lda+ridge",
    "M3_all": "pre-registered equal average of every strategy"}

z = np.load("work/dm/stack0023_cache.npz"); names = list(z["names"])
ids = pd.read_csv("data/test.csv", usecols=["id"])["id"].to_numpy()
TEST = {("full", "cbag"): np.load("work/dm/strat/final_full_cbag_test.npy"),
        ("full", "best1"): z["Xt"][:, names.index("ser_wide_lm_stack")].astype(np.float64)}
L = Ledger()
out = {}
for pool in ["full", "nowide"]:
    S = {os.path.basename(f)[len(pool) + 1:-4]: np.load(f) for f in sorted(glob.glob(f"work/dm/strat/{pool}_*.npz"))}
    oofs = {s: v["oof"] for s, v in S.items()}; infos = {s: json.loads(str(v["info"])) for s, v in S.items()}
    for m, mem in {"M1_views": ["base", "raw", "gauss", "two_views"], "M2_metas": ["base", "lda", "ridge"],
                   "M3_all": [s for s in S if s not in ("gauss_cbag", "hier")]}.items():
        oofs[m] = np.mean([zfold(oofs[s]) for s in mem], 0); infos[m] = mem
    ref = np.load(f"artifacts/{REF[pool]}/oof.npy"); base = oofs["base"]
    for s in sorted(oofs, key=lambda s: (s.startswith("M"), s)):
        p = oofs[s]; d, t5, se, pp = row(s, p, ref)
        note = f"{DESC[s]}. vs {REF[pool][:4]}: {d.mean()*1e5:+.2f}u, {int((d>0).sum())}/5 up, DeLong SE {se*1e5:.2f}u, P(private gain) {pp:.2f}"
        if s != "base":
            db, _, seb, ppb = row(s, p, base); note += f"; vs exact base: {db.mean()*1e5:+.2f}u, {int((db>0).sum())}/5"
        tp = TEST.get((pool, s))
        r = L.log(f"strat-{pool}-{s}", roc_auc_score(y, p), fold_scores=[roc_auc_score(y[folds == k], p[folds == k]) for k in range(5)],
                  model="stack_strategy", params={"strategy": s, "pool": pool, "solver": "exact damped Newton",
                  "script": "work/dm/stack_strategies.py", "per_fold": infos[s]}, notes=note, oof=p, test_pred=tp,
                  parent=REF[pool], tags=["stack", "strategy", pool])
        out[(pool, s)] = r["id"]
        if tp is not None:
            pd.DataFrame({"id": ids, "is_fraud": 1 / (1 + np.exp(-tp))}).to_csv(f"subs/{r['id']}.csv", index=False)
        print(r["id"], note[:150])
json.dump({f"{p}:{s}": i for (p, s), i in out.items()}, open("work/dm/strat/ledger_ids.json", "w"), indent=1)
