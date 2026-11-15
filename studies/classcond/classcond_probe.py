"""Class-conditional pseudo-likelihood features: does P(x_j | x_-j, y) carry signal beyond the stack?

    python studies/classcond/classcond_probe.py                       # build features (cached), then test on 0008 and 0007

For each target column j in TARGETS and each class c in {0, 1}: a LightGBM regressor predicts x_j from all other
columns, fitted on rows of class c only. A Gaussian with a class-specific residual sd turns the two predictions into
a log-likelihood ratio LLR_j = log N(x_j; mu1, s1) - log N(x_j; mu0, s0); also kept: the two standardised residuals.
The sum over j is a pseudo-likelihood generative classifier (a dependency network).

Leakage control (labels are used): everything is fitted inside each outer fold k of data/folds.csv. The fold's
training rows are split into two random halves; a training row's features come from the class models fitted on the
other half; fold-k rows and test rows get the average of both halves' models. Test features are the mean over the
five outer folds. Then the same paired incremental test as studies/masking (booster from the base OOF, vs control).
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "studies/masking")
sys.path.insert(0, "src")
from mask_recon import BOOL, CAT, NUM  # noqa: E402
from probe import incremental  # noqa: E402

TARGETS = ["velocity_score", "txn_count_last_24h", "amount_usd", "merchant_risk_score", "hours_since_last_txn"]
OUT = Path("work/classcond")
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def fit_pred(X, t, rows, apply_sets):
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.08, num_leaves=31, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=12)
    m.fit(X.iloc[rows], t[rows])
    return [m.predict(X.iloc[a]) for a in apply_sets]


def build(tr, te, y, folds):
    cache = OUT / "feats.npz"
    if cache.exists():
        z = np.load(cache)
        return z["F_tr"], z["F_te"], list(z["names"])
    full = pd.concat([tr.drop(columns="is_fraud"), te], ignore_index=True)
    X = full[NUM + CAT + BOOL].copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    for c in BOOL:
        X[c] = X[c].astype(np.int8)
    n, nt = len(tr), len(te)
    test_rows = np.arange(n, n + nt)
    names = []
    for j in TARGETS:
        names += [f"cc_llr_{j}", f"cc_r0_{j}", f"cc_r1_{j}"]
    names.append("cc_llr_sum")
    F_tr = np.zeros((n, len(names)), np.float32)
    F_te = np.zeros((nt, len(names)), np.float32)
    rng = np.random.default_rng(0)
    for k in range(5):
        tr_idx, va_idx = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        half = rng.random(len(tr_idx)) < 0.5
        H = [tr_idx[half], tr_idx[~half]]
        Fk_tr = np.zeros((len(tr_idx), len(names)), np.float32)
        Fk_va = np.zeros((len(va_idx), len(names)), np.float32)
        Fk_te = np.zeros((nt, len(names)), np.float32)
        for ji, j in enumerate(TARGETS):
            feats = [c for c in X.columns if c != j]
            Xj = X[feats]
            t = full[j].to_numpy(float)
            mu = {}  # (class, which-half-fitted) -> predictions for [other half, va, test]
            sd = {}
            for c in (0, 1):
                for h in (0, 1):
                    rows = H[h][y[H[h]] == c]
                    other = H[1 - h]
                    p_other, p_va, p_te = fit_pred(Xj, t, rows, [other, va_idx, test_rows])
                    # residual sd of class c, measured on the other half's class-c rows (out of sample)
                    oc = y[other] == c
                    sd[(c, h)] = np.std(t[other][oc] - p_other[oc]) + 1e-6
                    mu[(c, h)] = (p_other, p_va, p_te)
            s = {c: (sd[(c, 0)] + sd[(c, 1)]) / 2 for c in (0, 1)}

            def llr_block(m0, m1, x):
                l1 = -0.5 * ((x - m1) / s[1]) ** 2 - np.log(s[1])
                l0 = -0.5 * ((x - m0) / s[0]) ** 2 - np.log(s[0])
                return np.column_stack([l1 - l0, (x - m0) / s[0], (x - m1) / s[1]])

            # training rows: half h's rows get predictions from the models fitted on the other half (1 - h)
            for h in (0, 1):
                pos = np.flatnonzero(half if h == 0 else ~half)
                m0, m1 = mu[(0, 1 - h)][0], mu[(1, 1 - h)][0]
                Fk_tr[pos, 3 * ji:3 * ji + 3] = llr_block(m0, m1, t[H[h]])
            m0 = (mu[(0, 0)][1] + mu[(0, 1)][1]) / 2
            m1 = (mu[(1, 0)][1] + mu[(1, 1)][1]) / 2
            Fk_va[:, 3 * ji:3 * ji + 3] = llr_block(m0, m1, t[va_idx])
            m0 = (mu[(0, 0)][2] + mu[(0, 1)][2]) / 2
            m1 = (mu[(1, 0)][2] + mu[(1, 1)][2]) / 2
            Fk_te[:, 3 * ji:3 * ji + 3] = llr_block(m0, m1, t[test_rows])
            say(f"fold {k} {j}: sd legit {s[0]:.4f} fraud {s[1]:.4f}; val AUC of LLR "
                f"{roc_auc_score(y[va_idx], Fk_va[:, 3 * ji]):.4f}")
        for A in (Fk_tr, Fk_va, Fk_te):
            A[:, -1] = A[:, 0:3 * len(TARGETS):3].sum(1)
        say(f"fold {k}: val AUC of LLR sum {roc_auc_score(y[va_idx], Fk_va[:, -1]):.4f}")
        # the outer-fold OOF features: fold-k rows get Fk_va. (Fk_tr is what a model trained on fold k's training
        # part sees; for the incremental test below, every row's feature must be out-of-fold w.r.t. its own label,
        # which Fk_va gives for the fold-k rows.)
        F_tr[va_idx] = Fk_va
        F_te += Fk_te / 5
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, F_tr=F_tr, F_te=F_te, names=np.array(names))
    return F_tr, F_te, names


def main():
    tr, te = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    y = tr["is_fraud"].to_numpy().astype(int)
    folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
    F_tr, F_te, names = build(tr, te, y, folds)
    F = pd.DataFrame(F_tr, columns=names)
    print("OOF AUC of the pseudo-likelihood sum alone:", round(roc_auc_score(y, F["cc_llr_sum"]), 5))
    raw = tr[NUM + CAT + BOOL].copy()
    for c in CAT:
        raw[c] = raw[c].astype("category")
    for c in BOOL:
        raw[c] = raw[c].astype(np.int8)
    for base_path in ["artifacts/0008_lgbm-glmboost-valuete/oof.npy", "artifacts/0007_stack-pub-all/oof.npy"]:
        base = np.load(base_path).astype(np.float64)
        if base.min() >= 0 and base.max() <= 1:
            base = np.log(np.clip(base, 1e-7, 1 - 1e-7) / (1 - np.clip(base, 1e-7, 1 - 1e-7)))
        say(f"--- base {base_path}: AUC {roc_auc_score(y, base):.5f}")
        a0 = incremental("C0 control: raw", raw, base, y, folds)
        a1 = incremental("class-cond features", F, base, y, folds)
        a2 = incremental("raw + class-cond", F, base, y, folds, raw=raw)
        d = a2 - a0
        say(f"raw+class-cond vs control: {d.mean():+.6f} (folds {' '.join(f'{v:+.5f}' for v in d)}; "
            f"{(d > 0).sum()}/5 up)")


if __name__ == "__main__":
    main()
