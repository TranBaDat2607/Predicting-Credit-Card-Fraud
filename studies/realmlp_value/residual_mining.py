"""Is there room for a new RealMLP member on top of the 0023 stack? Steps 2 and 3 of studies/realmlp_value/README.md.

    python studies/realmlp_value/residual_mining.py [--stack 0023_stack-pub-all-q17-nosameer] [--skip-pairs]

Step 2 (residual mining): boost from the stack's OOF logit s with shallow LightGBM on the raw features (init_score = s), nested
over the frozen folds (early stopping on an inner 10% split of the training folds, never on the scored fold). If s + f beats s on
held-out folds, signal is left that the stack misses; gain importances say where. A fold-0 screen then fits the same booster on
single features and on feature pairs, so an interaction (pair gain above both singles) can be told from a main-effect miss.

Step 3 (does RealMLP point at that residual?): for each member m, u_m = logit-rank(m) minus its least-squares fit on s (the part of
m the stack does not explain, label-free). Report corr(u_m, f) with the step-2 residual increment f, and the nested gain of a
two-input logistic stack (s, u_m) over s alone. NN members are compared with non-NN members of the same stack.

Caveat: s on training folds comes from stackers that saw the scored fold's labels (a ~110-weight logistic model), so the gains
here are a slightly optimistic diagnostic, not a CV score. They are used to rank directions, not to log a model.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, "src")
import stack as S  # noqa: E402  (member paths and the logit-rank transform)

THREADS = 8  # physical cores
OUT = Path("studies/realmlp_value")
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=4, max_depth=2, min_child_samples=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=THREADS, verbose=-1, seed=0)
GEN_PAIRS = [("velocity_score", "txn_count_last_24h"), ("velocity_score", "hours_since_last_txn"),
             ("amount_usd", "merchant_risk_score")]  # class-specific couplings from studies/generative_eda


def load_features():
    df = pd.read_csv("data/train.csv").drop(columns=["id", "is_fraud"])
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype(np.int8)
        elif not pd.api.types.is_numeric_dtype(df[c]):  # object or pandas-3 str dtype
            u = set(df[c].astype(str).unique())
            df[c] = df[c].astype(str).map({"True": 1, "False": 0}).astype(np.int8) if u <= {"True", "False"} else df[c].astype(str).astype("category")
    return df


def boost_from(s_tr, X_tr, y_tr, X_va, s_va, cols):
    """shallow LightGBM on cols starting from the stack logit; early stop on an inner 10% split of the training rows."""
    a, b = train_test_split(np.arange(len(y_tr)), test_size=0.1, stratify=y_tr, random_state=0)
    dtr = lgb.Dataset(X_tr.iloc[a][cols], y_tr[a], init_score=s_tr[a], free_raw_data=False)
    dva = lgb.Dataset(X_tr.iloc[b][cols], y_tr[b], init_score=s_tr[b], reference=dtr)
    m = lgb.train(PARAMS, dtr, num_boost_round=3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    f = m.predict(X_va[cols], raw_score=True, num_iteration=m.best_iteration)
    return f, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="0023_stack-pub-all-q17-nosameer")
    ap.add_argument("--skip-pairs", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    y = pd.read_csv("data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy().astype(int)
    folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
    s = np.load(Path("artifacts") / args.stack / "oof.npy").astype(np.float64)
    X = load_features()
    feats = list(X.columns)
    res = {"stack": args.stack, "stack_auc": roc_auc_score(y, s)}
    print(f"stack {args.stack} OOF AUC {res['stack_auc']:.5f} | {len(feats)} features | {time.time() - t0:.0f}s", flush=True)

    # ---- step 2a: nested residual booster on all raw features
    f_all = np.zeros(len(y))
    imp = pd.Series(0.0, index=feats)
    per_fold = []
    for k in range(5):
        tr, va = folds != k, folds == k
        f, m = boost_from(s[tr], X[tr], y[tr], X[va], s[va], feats)
        f_all[va] = f
        imp += pd.Series(m.feature_importance("gain"), index=feats)
        per_fold.append((roc_auc_score(y[va], s[va]), roc_auc_score(y[va], s[va] + f), m.best_iteration))
        print(f"  fold {k}: stack {per_fold[-1][0]:.5f} -> +residual {per_fold[-1][1]:.5f} "
              f"({per_fold[-1][1] - per_fold[-1][0]:+.6f}, {m.best_iteration} trees) | {time.time() - t0:.0f}s", flush=True)
    gains = [b - a for a, b, _ in per_fold]
    res["step2_residual_all"] = {"pooled_gain": roc_auc_score(y, s + f_all) - res["stack_auc"], "fold_gains": gains,
                                 "folds_up": int(sum(g > 0 for g in gains)), "trees": [t for *_, t in per_fold],
                                 "f_sd": float(f_all.std())}
    imp = (imp / imp.sum()).sort_values(ascending=False)
    res["step2_importance"] = imp.round(4).to_dict()
    print(f"[step 2a] residual booster: pooled gain {res['step2_residual_all']['pooled_gain']:+.6f}, "
          f"{res['step2_residual_all']['folds_up']}/5 folds up, sd(f) {f_all.std():.4f}")
    print("  top gain importance:", ", ".join(f"{c} {v:.3f}" for c, v in imp.head(10).items()), flush=True)
    np.save("work/realmlp_value_residual_f.npy", f_all.astype(np.float32))  # train-row-keyed predictions stay out of git

    # ---- step 2b: fold-0 screen of single features and pairs (main-effect miss vs interaction)
    if not args.skip_pairs:
        tr, va = folds != 0, folds == 0
        base = roc_auc_score(y[va], s[va])
        top = list(imp.index[:8])
        single = {}
        for c in top:
            f, _ = boost_from(s[tr], X[tr], y[tr], X[va], s[va], [c])
            single[c] = roc_auc_score(y[va], s[va] + f) - base
        pairs = sorted(set(itertools.combinations(top, 2)) | {tuple(p) for p in GEN_PAIRS})
        pair = {}
        for a_, b_ in pairs:
            f, _ = boost_from(s[tr], X[tr], y[tr], X[va], s[va], [a_, b_])
            g = roc_auc_score(y[va], s[va] + f) - base
            sa = single.get(a_)
            sb = single.get(b_)
            if sa is None:
                fa, _ = boost_from(s[tr], X[tr], y[tr], X[va], s[va], [a_]); sa = single[a_] = roc_auc_score(y[va], s[va] + fa) - base
            if sb is None:
                fb, _ = boost_from(s[tr], X[tr], y[tr], X[va], s[va], [b_]); sb = single[b_] = roc_auc_score(y[va], s[va] + fb) - base
            pair[f"{a_} x {b_}"] = {"gain": g, "over_best_single": g - max(sa, sb)}
        res["step2_fold0_single"] = single
        res["step2_fold0_pairs"] = dict(sorted(pair.items(), key=lambda kv: -kv[1]["over_best_single"]))
        print("[step 2b] fold-0 singles:", ", ".join(f"{c} {g:+.6f}" for c, g in sorted(single.items(), key=lambda x: -x[1])))
        print("  pairs by gain over best single:")
        for n, v in list(res["step2_fold0_pairs"].items())[:10]:
            print(f"    {n:50s} gain {v['gain']:+.6f}  over best single {v['over_best_single']:+.6f}")
        print(f"  | {time.time() - t0:.0f}s", flush=True)

    # ---- step 3: the part of each member the stack does not explain, against the residual
    members = [(n, fo) for st in S.SETS["all"] + ["q17"] for n, fo, _ in S.PUBLIC[st]]
    members += [("own_0012_mlp-te", Path("artifacts/0012_mlp-te/oof.npy")),
                ("own_0004_lgbm-leaves4-valuete", Path("artifacts/0004_lgbm-leaves4-valuete/oof.npy"))]
    used = set(json.loads([l for l in open(".kaggle-gm/ledger.jsonl") if f'"{args.stack}"' in l][-1])["features"])
    members = [(n, fo) for n, fo in members if n in used or n.startswith("own_0012")]
    sz = (s - s.mean()) / s.std()
    fz = (f_all - f_all.mean()) / f_all.std()
    A = np.column_stack([np.ones(len(y)), sz])
    rows = []
    for n, fo in members:
        z = S.logit_rank(S.load_pred(fo).astype(np.float64)).astype(np.float64)
        z = (z - z.mean()) / z.std()
        u = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
        u /= u.std()
        o = np.zeros(len(y))
        for k in range(5):
            tr, va = folds != k, folds == k
            lr = LogisticRegression(C=1.0, solver="newton-cholesky").fit(np.column_stack([sz[tr], u[tr]]), y[tr])
            o[va] = lr.decision_function(np.column_stack([sz[va], u[va]]))
        fold_g = [roc_auc_score(y[folds == k], o[folds == k]) - roc_auc_score(y[folds == k], s[folds == k]) for k in range(5)]
        fam = "nn" if any(t in n for t in ("realmlp", "mlp")) else "other"
        rows.append({"member": n, "family": fam, "auc": roc_auc_score(y, z), "rho_stack": float(np.corrcoef(z, sz)[0, 1]),
                     "corr_u_resid": float(np.mean(u * fz)), "pair_gain": roc_auc_score(y, o) - res["stack_auc"],
                     "folds_up": int(sum(g > 0 for g in fold_g))})
    T = pd.DataFrame(rows).sort_values("pair_gain", ascending=False)
    res["step3"] = T.round(6).to_dict(orient="records")
    pd.set_option("display.width", 200)
    print("[step 3] unique part of each member vs the stack's residual (pair_gain = nested AUC of LR(s, u_m) minus s)")
    print(T.head(25).to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("  family means:\n" + T.groupby("family")[["corr_u_resid", "pair_gain"]].agg(["mean", "max"]).to_string())
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {OUT / 'results.json'} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
