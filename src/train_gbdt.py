"""Tabular training script (from the kaggle-grandmaster train_gbdt.py template) for playground-series-s6e11
(binary fraud detection, target is_fraud, metric from .kaggle-gm/competition.json).

GBDTs (LightGBM / XGBoost / CatBoost / sklearn HistGradientBoosting) plus diverse families
(linear, kNN, SVM, MLP via sklearn pipelines).

    python src/train_gbdt.py                         # full run
    python src/train_gbdt.py --model cat --name cat_v1 --notes "catboost on base features"
    python src/train_gbdt.py --smoke                  # 1 fold, few rounds — crash test
    python src/train_gbdt.py --seeds 42 43 44         # seed averaging
    python src/train_gbdt.py --model linear --name lin_v1   # diverse baselines on the same folds
    python src/train_gbdt.py --model mlp --name mlp_v1

What it guarantees:
  * uses the frozen folds in data/folds.csv (joined on id)
  * OOF predictions + fold-averaged test predictions, scored with the competition metric
  * label metrics handled properly (threshold / argmax / optimised rounding fitted on OOF)
  * every run logged to the experiment ledger with OOF/test artefacts and a submission file
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import kgkit  # noqa: F401  (a copy in third_party/: `python -m kgkit vendor third_party/`)
except ImportError:  # <workspace>/third_party/kgkit, else the plugin's (KGKIT_HOME, set by its session hook)
    _tp = Path(__file__).resolve().parents[1] / "third_party"
    sys.path.insert(0, str(_tp) if (_tp / "kgkit").is_dir() else os.environ.get("KGKIT_HOME", ""))
from kgkit import metrics as M
from kgkit import state as S
from kgkit.cv import split_indices
from kgkit.experiment import Ledger, seed_everything
from kgkit.thresholds import OptimizedRounder, best_threshold

# ----------------------------------------------------------------------------- config
CONFIG = dict(
    name=None,            # default: "<model>_baseline"
    train="data/train.csv",
    test="data/test.csv",
    sample="data/sample_submission.csv",
    folds=os.environ.get("KG_FOLDS_FILE", "data/folds.csv"),  # kgkit recheck points this at a re-drawn split
    id_col=None,          # default: from .kaggle-gm/competition.json
    target=None,          # default: from .kaggle-gm/competition.json
    metric=None,          # default: from .kaggle-gm/competition.json
    model="lgbm",         # lgbm | xgb | cat | hgb | linear | knn | svm | mlp
    device=os.environ.get("KG_DEVICE", "cpu"),  # cpu | cuda: GPU training for xgb, cat and lgbm (GPU build)
    task="binary",        # auto | binary | multiclass | regression  (is_fraud is a 0/1 float)
    drop=[],              # columns never used as features
    log_target=False,     # train on log1p(y) (RMSLE-style targets)
    seeds=[42],
    early_stopping=200,
    params={},            # overrides merged into the model defaults below
    notes="",
)

DEFAULTS = {
    "lgbm": dict(learning_rate=0.03, n_estimators=20000, num_leaves=63, min_child_samples=40, subsample=0.8,
                 subsample_freq=1, colsample_bytree=0.6, reg_alpha=0.1, reg_lambda=1.0, verbose=-1, n_jobs=-1),
    "xgb": dict(learning_rate=0.03, n_estimators=20000, max_depth=6, min_child_weight=5, subsample=0.8,
                colsample_bytree=0.6, reg_alpha=0.1, reg_lambda=1.0, tree_method="hist", enable_categorical=True,
                max_bin=256),
    "cat": dict(learning_rate=0.05, iterations=20000, depth=6, l2_leaf_reg=3, verbose=0, allow_writing_files=False),
    "hgb": dict(learning_rate=0.05, max_iter=2000, max_leaf_nodes=63, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.1),
    "linear": dict(alpha=1.0),  # Ridge / LogisticRegression(C=1/alpha)
    "knn": dict(n_neighbors=50, weights="distance"),
    "svm": dict(C=1.0),
    "mlp": dict(hidden_layer_sizes=[256, 128], alpha=1e-4, learning_rate_init=1e-3, max_iter=200,
                early_stopping=True),
}
SKLEARN_KINDS = ("linear", "knn", "svm", "mlp")
DEVICE_PARAMS = {"cuda": {"xgb": {"device": "cuda"}, "cat": {"task_type": "GPU"}}}


# Value-level target encoding (--te). The data is synthetic and rounded to cents: exact values and digit prefixes
# carry fraud signal that a smooth per-feature curve misses (reports/eda.md "Deep EDA"; studies/eda_deep/).
TE_CONT = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
           "velocity_score", "merchant_risk_score"]
TE_EXACT_EXTRA = ["customer_age"]  # integer column whose exact-value TE beat its raw AUC by +0.02
TE_ALPHA = {"exact": 50.0, "digit": 100.0}  # smoothing towards the prior (pseudo-rows)
TE_INNER_FOLDS = 5


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """True when two key arrays group the rows identically (one is a relabelling of the other)."""
    na, nb = len(pd.unique(a)), len(pd.unique(b))
    return na == nb and len(pd.unique(pd.Series(a).astype(str) + "|" + pd.Series(b).astype(str))) == na


def bpe_keys(raw_train: pd.DataFrame, raw_test: pd.DataFrame, existing: list) -> list:
    """GPT-2 BPE token keys (--te bpe; reports/series_recon_2026-11-16.md #1, S6E9 3rd/13th/20th). If the generator
    wrote numbers as GPT-2 tokens of the CSV text, fraud rates move at token boundaries, not decimal ones. For
    each continuous column, on " " + the exact CSV string: L1 = first token, L2 = first two tokens, LAST = last
    token + token count (the decimal part alone, a suffix key). A key that groups rows exactly like one already
    built for the column (e.g. L1 == integer part below 1000) is skipped."""
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    out = []
    for c in TE_CONT:
        s_tr, s_te = raw_train[c].astype(str), raw_test[c].astype(str)
        toks = {v: tuple(enc.encode(" " + v)) for v in pd.unique(pd.concat([s_tr, s_te]))}
        views = {"L1": lambda t: t[:1], "L2": lambda t: t[:2], "LAST": lambda t: (len(t), t[-1])}
        have = [k_tr for name, k_tr, _, _ in existing if name.endswith("_" + c)]
        for lvl, fn in views.items():
            codes = {v: i for i, v in enumerate(sorted({fn(t) for t in toks.values()}))}
            m = {v: codes[fn(t)] for v, t in toks.items()}
            k_tr, k_te = s_tr.map(m).to_numpy(np.int64), s_te.map(m).to_numpy(np.int64)
            if any(_same_partition(k_tr, h) for h in have):
                continue
            have.append(k_tr)
            out.append((f"te_bpe{lvl}_{c}", k_tr, k_te, TE_ALPHA["digit"]))
    return out


def te_keys(train: pd.DataFrame, test: pd.DataFrame, kinds: set[str], raw=None) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """(name, train keys, test keys, alpha) for every value-level encoding. Keys are integers on the cent grid:
    exact = the value in cents; digit prefixes = tens, integer part, tenths. A prefix identical to a finer one
    (e.g. tenths == exact for 1-decimal columns) is skipped. bpe: GPT-2 token keys of the raw CSV strings
    (`raw` = (train, test) frames of those strings, same row order)."""
    out = []
    for c in TE_CONT:
        cents = [np.round(d[c].to_numpy(dtype=float) * 100).astype(np.int64) for d in (train, test)]
        levels = []
        if "digit" in kinds:
            levels += [("tens", 1000), ("int", 100), ("tenths", 10)]
        if "exact" in kinds:
            levels += [("exact", 1)]
        seen = []
        for lvl, div in levels:
            k_tr, k_te = cents[0] // div, cents[1] // div
            nu = len(np.unique(k_tr))
            if nu in seen:
                continue
            seen.append(nu)
            out.append((f"te_{lvl}_{c}", k_tr, k_te, TE_ALPHA["exact" if lvl == "exact" else "digit"]))
    if "exact" in kinds:
        for c in TE_EXACT_EXTRA:
            out.append((f"te_exact_{c}", train[c].to_numpy(), test[c].to_numpy(), TE_ALPHA["exact"]))
    if "bpe" in kinds:
        out += bpe_keys(raw[0], raw[1], out)
    return out


def _te_map(k_fit, y_fit, k_apply, alpha, prior):
    g = pd.DataFrame({"k": k_fit, "y": y_fit}).groupby("k")["y"].agg(["sum", "count"])
    enc = (g["sum"] + alpha * prior) / (g["count"] + alpha)
    return pd.Series(k_apply).map(enc).fillna(prior).to_numpy(dtype=np.float32)


def value_te_fold(keys, y, tr_idx, n_train, seed):
    """Nested TE for one outer fold, fitted on the training part only (no outer-validation labels used):
    training rows get an inner 5-fold out-of-fold encoding, every other train row (the outer validation fold)
    and the test rows get the encoding fitted on the whole training part."""
    rng = np.random.default_rng(seed)
    inner = rng.integers(0, TE_INNER_FOLDS, len(tr_idx))
    y_tr = y[tr_idx]
    prior = float(y_tr.mean())
    other = np.setdiff1d(np.arange(n_train), tr_idx)
    tr_cols, te_cols = {}, {}
    for name, k_train, k_test, alpha in keys:
        col = np.empty(n_train, np.float32)
        kt = k_train[tr_idx]
        for j in range(TE_INNER_FOLDS):
            m = inner == j
            col[tr_idx[m]] = _te_map(kt[~m], y_tr[~m], kt[m], alpha, prior)
        col[other] = _te_map(kt, y_tr, k_train[other], alpha, prior)
        tr_cols[name] = col
        te_cols[name] = _te_map(kt, y_tr, k_test, alpha, prior)
    return pd.DataFrame(tr_cols), pd.DataFrame(te_cols)



def glm_offset(Xf, Xf_test, y, tr, cats, te_cols, C=1.0):
    """GLM-boost start (--glm-init): a logistic regression fitted on the training part of the fold, on the logits of
    the value-TE columns, standardised raw numerics and one-hot categoricals. Returns its logit for every train row
    and every test row; the trees then fit only what the GLM gets wrong (LightGBM init_score)."""
    from scipy.special import logit as _logit
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = [c for c in Xf.columns if c not in cats]

    def dense(D):
        return np.column_stack([_logit(np.clip(D[c].to_numpy(float), 1e-5, 1 - 1e-5)) if c in te_cols
                                else D[c].to_numpy(float) for c in num])

    A, A_te = dense(Xf), dense(Xf_test)
    sc = StandardScaler().fit(A[tr])
    oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(Xf.iloc[tr][cats].astype(str))
    Z = np.hstack([sc.transform(A), oh.transform(Xf[cats].astype(str))])
    Z_te = np.hstack([sc.transform(A_te), oh.transform(Xf_test[cats].astype(str))])
    lr = LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(Z[tr], y[tr])
    return lr.decision_function(Z), lr.decision_function(Z_te)


def add_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature engineering hook. Statistics that do not use the target may pool train+test.
    Target-based encodings must be computed out-of-fold (kgkit.features.oof_target_encode)."""
    for df in (train, test):  # booleans -> 0/1 ints (numeric for every model family)
        for c in df.columns:
            if df[c].dtype == bool:
                df[c] = df[c].astype(np.int8)
    return train, test


# ----------------------------------------------------------------------------- helpers
def infer_task(y: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 2:
        return "binary" if y.nunique() == 2 else "multiclass"
    if y.nunique() <= 20 and np.allclose(y % 1, 0):
        return "multiclass"
    return "regression"


def sklearn_pipeline(kind: str, task: str, p: dict, seed: int):
    """Impute + scale numerics (quantile-normal for the MLP), one-hot categoricals, then the estimator."""
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

    scale = (QuantileTransformer(output_distribution="normal", n_quantiles=200, random_state=seed)
             if kind == "mlp" else StandardScaler())
    pre = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), scale),
         make_column_selector(dtype_exclude="category")),
        (OneHotEncoder(handle_unknown="ignore", max_categories=50), make_column_selector(dtype_include="category")),
    )
    reg = task == "regression"
    if kind == "linear":
        from sklearn.linear_model import LogisticRegression, Ridge

        est = Ridge(alpha=p["alpha"]) if reg else LogisticRegression(C=1.0 / p["alpha"], max_iter=3000)
    elif kind == "knn":
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

        est = (KNeighborsRegressor if reg else KNeighborsClassifier)(**p)
    elif kind == "svm":
        from sklearn.svm import SVC, SVR

        est = SVR(**p) if reg else SVC(probability=True, random_state=seed, **p)
    else:
        from sklearn.neural_network import MLPClassifier, MLPRegressor

        p = {**p, "hidden_layer_sizes": tuple(p["hidden_layer_sizes"])}
        est = (MLPRegressor if reg else MLPClassifier)(random_state=seed, **p)
    return make_pipeline(pre, est)


def make_model(kind: str, task: str, params: dict, seed: int, n_classes: int):
    p = {**DEFAULTS[kind], **params}
    if kind in SKLEARN_KINDS:
        return sklearn_pipeline(kind, task, p, seed)
    if kind == "lgbm":
        import lightgbm as lgb

        cls = lgb.LGBMRegressor if task == "regression" else lgb.LGBMClassifier
        return cls(random_state=seed, **p)
    if kind == "xgb":
        import xgboost as xgb

        cls = xgb.XGBRegressor if task == "regression" else xgb.XGBClassifier
        return cls(random_state=seed, **p)
    if kind == "cat":
        import catboost as cb

        cls = cb.CatBoostRegressor if task == "regression" else cb.CatBoostClassifier
        return cls(random_seed=seed, **p)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    cls = HistGradientBoostingRegressor if task == "regression" else HistGradientBoostingClassifier
    return cls(random_state=seed, categorical_features="from_dtype", **p)


def fit(model, kind, X_tr, y_tr, X_va, y_va, cats, es):
    if kind == "lgbm":
        import inspect

        import lightgbm as lgb

        # LightGBM >= 4.7 renamed eval_set to eval_X/eval_y; Kaggle images may ship older versions
        if "eval_X" in inspect.signature(model.fit).parameters:
            evals = dict(eval_X=(X_va,), eval_y=(y_va,))
        else:
            evals = dict(eval_set=[(X_va, y_va)])
        model.fit(X_tr, y_tr, callbacks=[lgb.early_stopping(es, verbose=False)], **evals)
        return model, getattr(model, "best_iteration_", None)
    if kind == "xgb":
        model.set_params(early_stopping_rounds=es)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        if model.get_params().get("device", "cpu") != "cpu":
            model.set_params(device="cpu")
        return model, getattr(model, "best_iteration", None)
    if kind == "cat":
        model.fit(X_tr, y_tr, cat_features=cats, eval_set=(X_va, y_va), early_stopping_rounds=es, use_best_model=True)
        return model, model.get_best_iteration()
    model.fit(X_tr, y_tr)
    return model, getattr(model, "n_iter_", None)


def predict(model, task, X):
    if task == "regression":
        return model.predict(X)
    p = model.predict_proba(X)
    return p[:, 1] if task == "binary" else p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--model", choices=list(DEFAULTS))
    ap.add_argument("--device", choices=["cpu", "cuda"],
                    help="cuda: train xgb/cat (and lgbm with a GPU build) on the GPU (default: KG_DEVICE or cpu)")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--params", type=json.loads, help='JSON overrides, e.g. \'{"num_leaves": 127}\'')
    ap.add_argument("--notes")
    ap.add_argument("--smoke", action="store_true", help="1 fold, 50 rounds, no ledger/submission")
    ap.add_argument("--glm-init", action="store_true", help="GLM-boost: LightGBM starts from an in-fold logistic "
                    "regression's logit on the value-TE logits + raw + one-hot (needs --te)")
    ap.add_argument("--parent", help="ledger id of the accepted baseline this run is compared with")
    ap.add_argument("--te", default="", help="value-level nested target encoding: comma list of exact,digit,bpe "
                    "(exact values in cents; tens / integer / tenths prefixes; GPT-2 BPE token keys of the CSV "
                    "strings), fitted inside each outer fold")
    ap.add_argument("--mask-recon", action="store_true", help="add label-free masked-feature reconstruction "
                    "residuals (src/mask_recon.py: each numeric column predicted from all others, train+test cross-fit)")
    ap.add_argument("--es-inner", type=float, default=0.0, metavar="FRAC",
                    help="lgbm only: early-stop on a stratified FRAC slice of the training part (never the scored "
                    "fold), then refit on the whole training part at best_iter / (1 - FRAC) trees")
    ap.add_argument("--scheme", choices=["f5", "10in5"], default="f5",
                    help="10in5: split each fold in two stratified halves; each half is scored by a model trained "
                    "on every other row (90%%); test = mean of the 10 models")
    ap.add_argument("--fold-seed", type=int, default=None,
                    help="draw StratifiedKFold(5, shuffle, seed) on the target instead of the frozen folds "
                    "(multi-split bagging, backlog #23); fold scores are then on that split")
    ap.add_argument("--save-fold-test", action="store_true",
                    help="also save each job's test predictions: artifacts/<id>/test_jobs.npy + jobs.json")
    args = ap.parse_args()
    if args.es_inner and not 0 < args.es_inner < 0.5:
        raise SystemExit("--es-inner: a fraction in (0, 0.5)")
    te_kinds = {k for k in args.te.split(",") if k}
    if te_kinds - {"exact", "digit", "bpe"}:
        raise SystemExit(f"--te: unknown kinds {te_kinds - {'exact', 'digit', 'bpe'}}")
    cfg = dict(CONFIG)
    for k in ("name", "model", "device", "seeds", "notes"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    cfg["name"] = cfg["name"] or f"{cfg['model']}_baseline"
    cfg["params"] = {**DEVICE_PARAMS.get(cfg["device"], {}).get(cfg["model"], {}), **cfg["params"]}
    if args.params:
        cfg["params"] = {**cfg["params"], **args.params}
    if cfg["device"] == "cuda" and cfg["model"] == "lgbm":
        from kgkit.featsearch import lightgbm_device_params

        dev, note = lightgbm_device_params("cuda")
        print(f"note: {note}")
        cfg["params"] = {**dev, **cfg["params"]}
    elif cfg["device"] != "cpu" and cfg["model"] not in DEVICE_PARAMS.get(cfg["device"], {}):
        print(f"note: --device {cfg['device']} has no effect on {cfg['model']} (CPU only in this template)")

    st = S.load()
    id_col = cfg["id_col"] or (st.id_col if st else None) or None
    target = cfg["target"] or (st.target if st else None)
    metric = M.get(cfg["metric"] or (st.metric if st else "auc"))
    if not target:
        raise SystemExit("set CONFIG['target'] or run `python -m kgkit init` with --target")

    t0 = time.time()
    train, test = pd.read_csv(cfg["train"]), pd.read_csv(cfg["test"])
    folds_df = pd.read_csv(cfg["folds"])
    if id_col and id_col in folds_df.columns:
        train = train.merge(folds_df[[id_col, "fold"]], on=id_col, how="left", validate="one_to_one")
    else:
        if len(folds_df) != len(train):
            raise SystemExit("folds.csv has no id column and a different row count than train")
        train["fold"] = folds_df["fold"].to_numpy()
    if train["fold"].isna().any():
        raise SystemExit("some training rows have no fold — regenerate folds.csv")
    train, test = add_features(train, test)
    if args.mask_recon:
        from mask_recon import load_or_build

        r_tr, r_te = load_or_build(train.drop(columns=[target, "fold"]), test)
        train = pd.concat([train.reset_index(drop=True), r_tr], axis=1)
        test = pd.concat([test.reset_index(drop=True), r_te], axis=1)
        print(f"mask-recon: +{r_tr.shape[1]} columns")

    y_raw = train[target]
    task = infer_task(y_raw) if cfg["task"] == "auto" else cfg["task"]
    classes = None
    if task == "regression":
        y = np.log1p(y_raw.to_numpy(dtype=float)) if cfg["log_target"] else y_raw.to_numpy(dtype=float)
    else:
        classes, y = np.unique(y_raw.to_numpy(), return_inverse=True)
    n_classes = 1 if classes is None else len(classes)

    drop = set(cfg["drop"]) | {target, "fold"} | ({id_col} if id_col else set())
    feats = [c for c in train.columns if c not in drop and c in test.columns]
    cats = [c for c in feats if not pd.api.types.is_numeric_dtype(train[c]) or pd.api.types.is_bool_dtype(train[c])]
    for c in cats:  # shared category vocabulary across train/test
        dtype = pd.CategoricalDtype(pd.concat([train[c], test[c]]).astype(str).unique())
        train[c], test[c] = train[c].astype(str).astype(dtype), test[c].astype(str).astype(dtype)
    if cfg["model"] == "cat":
        for c in cats:
            train[c], test[c] = train[c].astype(str), test[c].astype(str)
    X, X_test = train[feats], test[feats]
    folds = train["fold"].astype(int).to_numpy()
    if args.fold_seed is not None:  # multi-split bagging: another StratifiedKFold draw on the target
        from sklearn.model_selection import StratifiedKFold

        folds = np.zeros(len(train), int)
        for k, (_, va_) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.fold_seed)
                                     .split(np.zeros(len(train)), train[target].to_numpy().astype(int))):
            folds[va_] = k
        print(f"folds: StratifiedKFold(5, shuffle, {args.fold_seed}) on {target} (not data/folds.csv)")

    params = dict(cfg["params"])
    if args.smoke:
        n_key = {"lgbm": "n_estimators", "xgb": "n_estimators", "cat": "iterations", "hgb": "max_iter",
                 "mlp": "max_iter"}.get(cfg["model"])
        if n_key:
            params[n_key] = 50
    oof = np.zeros((len(train), n_classes)) if task == "multiclass" else np.zeros(len(train))
    test_pred = np.zeros((len(test), n_classes)) if task == "multiclass" else np.zeros(len(test))
    fold_scores, best_iters = [], []
    train_scores = []  # in-sample metric on each fold's training rows (overfitting gap vs fold_scores)
    fold_list = list(split_indices(folds))[: 1 if args.smoke else None]
    raw = None
    if "bpe" in te_kinds:  # the exact CSV text of each value (float parsing would drop e.g. trailing zeros)
        raw = tuple(pd.read_csv(p, dtype=str, usecols=[id_col] + TE_CONT) for p in (cfg["train"], cfg["test"]))
        for r, d in zip(raw, (train, test)):
            if not (r[id_col].astype(np.int64).to_numpy() == d[id_col].to_numpy()).all():
                raise SystemExit("raw CSV strings are not in the training frame's row order")
    keys = te_keys(train, test, te_kinds, raw) if te_kinds else []
    if keys:
        print(f"value TE ({','.join(sorted(te_kinds))}): {len(keys)} columns: " + ", ".join(k[0] for k in keys))
    jobs = [(str(f), tr, va) for f, tr, va in fold_list]
    if args.scheme == "10in5":  # each frozen fold in two stratified halves; a half is scored by a 90% model
        from sklearn.model_selection import StratifiedKFold

        jobs = []
        for f, tr, va in fold_list:
            for h, (_, b) in enumerate(StratifiedKFold(2, shuffle=True, random_state=100 + f)
                                       .split(np.zeros(len(va)), y[va])):
                hold = np.sort(va[b])
                jobs.append((f"{f}{'ab'[h]}", np.setdiff1d(np.arange(len(train)), hold), hold))
        print(f"scheme 10in5: {len(jobs)} jobs, training rows per job {len(jobs[0][1])} "
              f"(5-fold: {len(fold_list[0][1])})")
    test_jobs = []
    for seed in cfg["seeds"]:
        seed_everything(seed)
        for j, (f, tr, va) in enumerate(jobs):
            Xf, Xf_test = X, X_test
            if keys:  # per-fold features: encodings see only this fold's training labels
                te_tr, te_te = value_te_fold(keys, y, tr, len(train),
                                             seed + 1000 * int(f) if args.scheme == "f5" else seed + 1000 * j + 7)
                Xf = pd.concat([X.reset_index(drop=True), te_tr], axis=1)
                Xf_test = pd.concat([X_test.reset_index(drop=True), te_te], axis=1)
            model = make_model(cfg["model"], task, params, seed, n_classes)
            if args.es_inner:  # honest stop: early stopping on an inner slice of the training part, then a refit
                import lightgbm as lgb
                from sklearn.model_selection import train_test_split

                if cfg["model"] != "lgbm":
                    raise SystemExit("--es-inner: lgbm only")
                fit_i, es_i = train_test_split(tr, test_size=args.es_inner, stratify=y[tr],
                                               random_state=seed * 1000 + j)
                te_cols = {k[0] for k in keys}
                if args.glm_init:
                    o_es, _ = glm_offset(Xf, Xf_test, y, fit_i, cats, te_cols)
                    model.fit(Xf.iloc[fit_i], y[fit_i], init_score=o_es[fit_i], eval_set=[(Xf.iloc[es_i], y[es_i])],
                              eval_init_score=[o_es[es_i]],
                              callbacks=[lgb.early_stopping(cfg["early_stopping"], verbose=False)])
                else:
                    model.fit(Xf.iloc[fit_i], y[fit_i], eval_set=[(Xf.iloc[es_i], y[es_i])],
                              callbacks=[lgb.early_stopping(cfg["early_stopping"], verbose=False)])
                it_es = model.best_iteration_
                it = max(1, int(round(it_es / (1 - args.es_inner))))
                model = make_model(cfg["model"], task, {**params, "n_estimators": it}, seed, n_classes)
                if args.glm_init:
                    off, off_te = glm_offset(Xf, Xf_test, y, tr, cats, te_cols)
                    model.fit(Xf.iloc[tr], y[tr], init_score=off[tr])
                    raw = lambda Xs, o: 1 / (1 + np.exp(-(model.predict(Xs, raw_score=True) + o)))
                    p_tr, p_va, p_te = raw(Xf.iloc[tr], off[tr]), raw(Xf.iloc[va], off[va]), raw(Xf_test, off_te)
                else:
                    model.fit(Xf.iloc[tr], y[tr])
                    p_tr, p_va, p_te = (predict(model, task, Xf.iloc[tr]), predict(model, task, Xf.iloc[va]),
                                        predict(model, task, Xf_test))
                print(f"    job {f}: inner-slice best_iter {it_es} -> refit {it} trees on {len(tr)} rows", flush=True)
            elif args.glm_init:  # GLM-boost: trees start from the in-fold GLM's logit
                import lightgbm as lgb

                off, off_te = glm_offset(Xf, Xf_test, y, tr, cats, {k[0] for k in keys})
                model.fit(Xf.iloc[tr], y[tr], init_score=off[tr], eval_set=[(Xf.iloc[va], y[va])],
                          eval_init_score=[off[va]], callbacks=[lgb.early_stopping(cfg["early_stopping"], verbose=False)])
                it = model.best_iteration_
                raw = lambda Xs, o: 1 / (1 + np.exp(-(model.predict(Xs, raw_score=True) + o)))
                p_tr, p_va, p_te = raw(Xf.iloc[tr], off[tr]), raw(Xf.iloc[va], off[va]), raw(Xf_test, off_te)
                print(f"    GLM alone fold {f}: {metric(y[va], off[va]):.5f}", flush=True)
            else:
                model, it = fit(model, cfg["model"], Xf.iloc[tr], y[tr], Xf.iloc[va], y[va], cats, cfg["early_stopping"])
                p_tr, p_va, p_te = (predict(model, task, Xf.iloc[tr]), predict(model, task, Xf.iloc[va]),
                                    predict(model, task, Xf_test))
            best_iters.append(it)
            if task == "binary" and metric.kind != "label":
                train_scores.append(float(metric(y[tr], p_tr)))
            oof[va] += p_va / len(cfg["seeds"])
            test_pred += p_te / (len(cfg["seeds"]) * len(jobs))
            test_jobs.append(np.asarray(p_te, dtype=np.float32))
            print(f"  seed {seed} job {f}: best_iter {it} | {time.time() - t0:.0f}s", flush=True)
    va_mask = np.isin(folds, [f for f, _, _ in fold_list])

    # ------------------------------------------------------------ metric-space conversion
    def decode(p_oof, p_test):
        """Map raw model outputs to what the metric (and submission) expects."""
        if task == "regression" and cfg["log_target"]:
            p_oof, p_test = np.expm1(p_oof), np.expm1(p_test)
        if metric.kind != "label":
            return p_oof, p_test, {}
        if task == "binary":
            t, _ = best_threshold(y[va_mask], p_oof[va_mask], metric.name)
            return (p_oof >= t).astype(int), (p_test >= t).astype(int), {"threshold": t}
        if task == "multiclass":
            return p_oof.argmax(1), p_test.argmax(1), {}
        r = OptimizedRounder(metric=metric.name).fit(p_oof[va_mask], y_raw.to_numpy()[va_mask])
        return r.predict(p_oof), r.predict(p_test), {"thresholds": r.thresholds_.tolist()}

    oof_m, test_m, post = decode(oof, test_pred)
    y_metric = y_raw.to_numpy() if task == "regression" else y
    for f, _, va in fold_list:
        fold_scores.append(metric(y_metric[va], oof_m[va]))
    cv = metric(y_metric[va_mask], oof_m[va_mask])
    print(f"[{cfg['name']}] {metric.name} CV {cv:.5f} +/- {np.std(fold_scores):.5f} | folds "
          + " ".join(f"{s:.4f}" for s in fold_scores) + f" | {time.time() - t0:.0f}s")
    if train_scores:
        print(f"[{cfg['name']}] train {metric.name} (in-sample, mean of folds) {np.mean(train_scores):.5f} | folds "
              + " ".join(f"{s:.4f}" for s in train_scores))
    if args.smoke:
        print("smoke run OK (not logged)")
        return

    rec = Ledger().log(
        cfg["name"], cv, fold_scores=fold_scores,
        params={**DEFAULTS[cfg["model"]], **params, **post,
                **({"te": sorted(te_kinds), "te_alpha": TE_ALPHA, "te_inner_folds": TE_INNER_FOLDS} if keys else {}),
                **({"glm_init": True} if args.glm_init else {}),
                **({"es_inner": args.es_inner} if args.es_inner else {}),
                **({"scheme": args.scheme} if args.scheme != "f5" else {}),
                **({"fold_seed": args.fold_seed} if args.fold_seed is not None else {})},
        features=feats + [k[0] for k in keys], model=cfg["model"], notes=cfg["notes"], oof=oof, test_pred=test_pred,
        task=task, seeds=cfg["seeds"], best_iterations=best_iters, runtime_s=round(time.time() - t0, 1),
        parent=args.parent, train_scores=train_scores or None,
        train_cv=float(np.mean(train_scores)) if train_scores else None,
    )
    if args.save_fold_test:  # per-job test predictions (a fold-safe teacher needs the models that never saw fold k)
        adir = Path("artifacts") / rec["id"]
        np.save(adir / "test_jobs.npy", np.vstack(test_jobs))
        with open(adir / "jobs.json", "w") as fh:
            json.dump({"jobs": [f for f, _, _ in jobs], "seeds": cfg["seeds"], "order": "seed-major"}, fh)
        print(f"saved {adir}/test_jobs.npy ({len(test_jobs)} x {len(test)})")
    sample = pd.read_csv(cfg["sample"])
    key = sample.columns[0]
    value_cols = list(sample.columns[1:])
    pred = pd.DataFrame(index=test.index)
    if task == "multiclass" and len(value_cols) == n_classes and metric.kind != "label":
        names = list(map(str, classes))
        order = [names.index(str(c)) if str(c) in names else i for i, c in enumerate(value_cols)]
        pred[value_cols] = test_pred[:, order]
    elif task != "regression" and metric.kind == "label":
        pred[value_cols[0]] = classes[test_m]
    else:
        pred[value_cols[0]] = test_m
    if key in test.columns:  # align to sample_submission's id order
        pred.insert(0, key, test[key].to_numpy())
        sub = sample[[key]].merge(pred, on=key, how="left")
    else:  # no id in test: rely on identical row order
        sub = pd.concat([sample[[key]].reset_index(drop=True), pred.reset_index(drop=True)], axis=1)
    Path("subs").mkdir(exist_ok=True)
    out = Path("subs") / f"{rec['id']}.csv"
    sub.to_csv(out, index=False)
    Ledger().update(rec["id"], submission=str(out).replace("\\", "/"))
    print(f"logged {rec['id']} -> {out}")


if __name__ == "__main__":
    main()
