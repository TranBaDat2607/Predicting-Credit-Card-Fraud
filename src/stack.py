"""Nested logistic stack over our own ledger members and public OOF banks on the shared frozen folds.

    python src/stack.py --name stack_pub_v1 --members-set core
    python src/stack.py --name stack_pub_v1 --smoke          # 1 outer fold

Every member is an out-of-fold prediction on data/folds.csv (checked: the bank's folds.csv / fold_ids.npy must
equal ours row for row) plus a test prediction. Each column is mapped to logit ranks, L = logit((rank - 0.5) / n),
separately on train and test (only the order matters for AUC; refits and fold means have different scales).

Nested CV: for each outer fold k, a LogisticRegression is fitted on the other four folds' OOF rows, its C chosen
by an inner 4-fold CV on those rows only, and it predicts fold k. The reported CV is the AUC of those predictions.
The test prediction comes from the same recipe fitted on all training rows (C chosen by inner CV on all rows).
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
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
from kgkit.experiment import Ledger  # noqa: E402

EXT = Path("data/ext")
CS = [0.003, 0.01, 0.03, 0.1, 1.0]

# (member name, oof path, test path). Public banks: other people's models on our folds (see reports/public_work_*.md)
BANK = EXT / "s6e11-oof-bank"
SER = EXT / "s6e11-fraud-series-artifacts"
MS = EXT / "s6e11-fraud-oof-test-17-single-models"
PUBLIC = {
    "core": [(f"bank_{n}", BANK / f"oof_{n}.npy", BANK / f"test_{n}.npy") for n in [
        "gb_bag10", "gbx_bag5", "gbc_bag3", "gbn_bag5_w512", "gbn_bag5_w128", "gbe_bag3", "gbr_bag3",
        "lgb_diglead_l3_bag", "lgb_diglead_bag5", "glm_dl_s50_bag", "lgb_dig_s100_bag5", "ebm_i25_bag4",
        "lgb_dig_l7", "glm_ohk2_bag", "ebm_dig", "realmlp_dig_s2", "lgb_rawdig_l4", "lgb_raw_l4_cnt",
        "realmlp_te", "xgb_raw_d3"]],
    "ms17": [(f"ms_{n}", MS / f"oof_{n}.npy", MS / f"test_{n}.npy") for n in [
        "boost_j", "glm_j", "glm_spline", "glm_te", "glm_te_nc", "glm_v2", "lgb_c", "lgb_fe_decimals",
        "lgb_glmboost", "lgb_raw", "lgb_te", "lgb_teacher", "lgb_v1", "lgb_v2", "xgb_te", "xgb_v1", "xgb_v2"]],
    "lm": [
        ("lm_gpt2_masaya", EXT / "s6e11-gpt2-target-first-oof/oof.npy", EXT / "s6e11-gpt2-target-first-oof/test.npy"),
        ("lm_gpt2_s2026", EXT / "s6e11-target-first-gpt2-seed-2026/gpt2_s2026_oof_5fold.npy",
         EXT / "s6e11-target-first-gpt2-seed-2026/gpt2_s2026_test_f0.npy"),
        ("lm_megayak", EXT / "s6e11-target-first-lm/lm_oof.npy", EXT / "s6e11-target-first-lm/lm_test.npy"),
        ("lm_compact_s7", EXT / "s6e11-compact-lm-seed7/lm7_oof_5fold.npy",
         EXT / "s6e11-compact-lm-seed7/lm7_test_5fold.npy"),
    ],
}
PUBLIC["bank_all"] = [(f"bank_{p.stem[4:]}", p, BANK / f"test_{p.stem[4:]}.npy")
                      for p in sorted(BANK.glob("oof_*.npy")) if (BANK / f"test_{p.stem[4:]}.npy").exists()]
# goodpjw2008's two wide stacks: their published NESTED OOF (weights refit without the scored fold) + test file,
# and the five GLM-boost seeds of Part 6
PUBLIC["series"] = [
    ("ser_wide_lm_stack", SER / "wide_lm_stack_nested.npy", SER / "wide_lm_stack_test.npy"),
    ("ser_wide_stack", SER / "wide_stack_nested.npy", SER / "wide_stack_test.npy"),
] + [(f"ser_gb_s{i}", SER / f"gb_s{i}_oof.npy", SER / f"gb_s{i}_full.npy") for i in range(5)]
# alexchilton/s6e11-oof-predictions: 38 members keyed by fingerprint (oof_manifest.json). Its folds are
# StratifiedKFold(5, shuffle=True, random_state=42).split(X, y) (no fold file; re-derived in check_folds). CAVEAT: its GBDT and
# TabM members early-stop on the scored fold, so their OOFs are slightly optimistic. The spline GLM is bank_glm_sb (rho 1.0).
ALEX = EXT / "s6e11-oof-predictions"
_ALEX_DUP = {"spline_glm_88df84742d"}
PUBLIC["alex"] = ([(f"alex_{k}", ALEX / f"oof_{k}.npy", ALEX / f"test_{k}.npy")
                   for k in json.loads((ALEX / "oof_manifest.json").read_text()) if k not in _ALEX_DUP]
                  if (ALEX / "oof_manifest.json").exists() else [])
# amanatar/s6e11-rank1-q17-meta-bundle: 16 streams in one npz (with a fold column). Left out: the 0.95370 anchor (a replay of a
# public-probed file) and six streams already in "all" (rho 1.0: the four LMs, gbn_bag5_w512, gb_bag5).
Q17 = EXT / "s6e11-rank1-q17-meta-bundle/rank1_q17_streams.npz"
PUBLIC["q17"] = [(f"q17_{n}", f"{Q17}:oof_{n}", f"{Q17}:test_{n}") for n in [
    "tabpfn_slimypunk_tp1", "sadam_tabpfn_100k_tp3", "yekenot_realmlp", "alex_glm_gen", "daoviet_gpdvae",
    "sameer_glm10f", "sadam_v6_gb_xgb", "sadam_v6_gb_lgb", "sadam_v4_cat", "megayak_shallow_tree"]]
SETS = {"core": ["core", "lm"], "wide": ["core", "ms17", "lm"], "all": ["bank_all", "ms17", "lm", "series"],
        "all_nostack": ["bank_all", "ms17", "lm"], "own": []}


def load_pred(spec) -> np.ndarray:
    """a .npy path, or 'file.npz:key'"""
    s = str(spec)
    if ".npz:" in s:
        f, k = s.split(":", 1)
        with np.load(f, allow_pickle=False) as z:
            return z[k]
    return np.load(spec, allow_pickle=False)


def logit_rank(v: np.ndarray) -> np.ndarray:
    r = rankdata(v, method="average")
    return logit((r - 0.5) / len(v)).astype(np.float32)


def check_folds(folds: np.ndarray, y: np.ndarray, added=()) -> None:
    fb = pd.read_csv(BANK / "folds.csv")
    assert (fb["fold"].to_numpy() == folds).all(), "oof-bank folds differ from data/folds.csv"
    for f in (MS / "fold_ids.npy", EXT / "s6e11-gpt2-target-first-oof/fold_ids.npy"):
        assert (np.load(f, allow_pickle=False) == folds).all(), f"{f} folds differ from data/folds.csv"
    if "q17" in added:
        with np.load(Q17, allow_pickle=False) as z:
            assert (z["folds"] == folds).all() and (z["y_train"] == y).all(), "q17 bundle folds/labels differ"
    if "alex" in added:  # alexchilton's split, re-derived from his code: StratifiedKFold(5, True, 42).split(X, y)
        from sklearn.model_selection import StratifiedKFold
        f2 = np.empty(len(y), int)
        for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
            f2[va] = k
        assert (f2 == folds).all(), "alexchilton's split differs from data/folds.csv"


class NewtonLR:
    """Exact L2 logistic regression (intercept unpenalized) by damped Newton with a backtracking line search.
    sklearn's newton-cholesky falls back to lbfgs on the collinear member logits (ill-conditioned Hessian) and may
    stop short; this one stops on the relative objective change (S6E9 13th: an early stop cost 0.35e-5)."""

    def __init__(self, C, iters=50, tol=1e-10):
        self.C, self.iters, self.tol = C, iters, tol

    def fit(self, X, y):
        from scipy.special import expit
        n, k = X.shape
        Xb = np.column_stack([X, np.ones(n)])
        reg = np.r_[np.full(k, 1.0 / self.C), 0.0]
        w = np.zeros(k + 1)

        def obj(w):
            z = Xb @ w
            return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * np.sum(reg * w * w)

        f = obj(w)
        self.n_iter_ = 0
        for it in range(self.iters):
            p = expit(Xb @ w)
            g = Xb.T @ (p - y) + reg * w
            H = (Xb * (p * (1 - p))[:, None]).T @ Xb + np.diag(reg + 1e-9)
            step = np.linalg.solve(H, g)
            t = 1.0
            while (fn := obj(w - t * step)) > f - 1e-4 * t * (g @ step) and t > 1e-8:
                t *= 0.5
            w, f_old, f = w - t * step, f, fn
            self.n_iter_ = it + 1
            if f_old - f < self.tol * max(1.0, abs(f)):
                break
        self.coef_, self.intercept_ = w[None, :-1], w[-1:]
        return self

    def decision_function(self, X):
        return X @ self.coef_[0] + self.intercept_[0]


SOLVER = "sklearn"


def fit_lr(X, y, C):
    if SOLVER == "newton":
        return NewtonLR(C).fit(X, y)
    return LogisticRegression(C=C, solver="newton-cholesky", max_iter=200).fit(X, y)


def choose_c(X, y, fold_of_row, rng_folds=4):
    """inner CV over the given rows: split their outer-fold labels into rng_folds groups (whole outer folds)."""
    groups = np.unique(fold_of_row)
    scores = {}
    for C in CS:
        p = np.zeros(len(y))
        for g in groups:
            m = fold_of_row == g
            p[m] = fit_lr(X[~m], y[~m], C).decision_function(X[m])
        scores[C] = roc_auc_score(y, p)
    best = max(scores, key=scores.get)
    return best, scores


def auc_refine(X, y, w0, lam, n_neg=100, seed=0):
    """AUC-direct refinement (--auc-refine; S6E9 2nd): starting from the LR weights w0, minimise the mean pairwise
    logistic loss log(1 + exp(-(s_pos - s_neg))) over every positive x n_neg sampled negatives, plus
    lam/2 * ||w - w0||^2 (shrinkage toward the LR solution). The intercept cancels in pairs. Returns new weights."""
    from scipy.optimize import minimize
    from scipy.special import expit
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    pi = np.repeat(pos, n_neg)
    ni = rng.choice(neg, len(pi), replace=True)
    D = (X[pi] - X[ni]).astype(np.float32)

    def fg(w):
        m = D @ w.astype(np.float32)
        loss = np.mean(np.logaddexp(0, -m)) + 0.5 * lam * np.sum((w - w0) ** 2)
        g = -(D.T @ expit(-m).astype(np.float32)) / len(m) + lam * (w - w0)
        return float(loss), g.astype(np.float64)

    return minimize(fg, w0.copy(), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x


def refined_scores(X, y, C, lam):
    """LR at C, then the AUC refinement at lam; returns a scorer (decision function)."""
    lr = fit_lr(X, y, C)
    if lam is None:
        return lr.decision_function, lr.coef_[0]
    w = auc_refine(X, y, lr.coef_[0], lam)
    return (lambda Z: Z @ w), w


def choose_lam(X, y, fold_of_row, C, lams):
    """inner CV over whole outer folds for the refinement strength (None = plain LR)."""
    groups = np.unique(fold_of_row)
    scores = {}
    for lam in [None] + list(lams):
        p = np.zeros(len(y))
        for g in groups:
            m = fold_of_row == g
            p[m] = refined_scores(X[~m], y[~m], C, lam)[0](X[m])
        scores[lam] = roc_auc_score(y, p)
    return max(scores, key=scores.get), scores


def main():
    global SOLVER, CS
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--members-set", default="core", choices=list(SETS))
    ap.add_argument("--own", nargs="*", default=["0004_lgbm-leaves4-valuete"], help="ledger ids of our members")
    ap.add_argument("--add", nargs="*", default=[], choices=["alex", "q17"], help="extra public sets on top of --members-set")
    ap.add_argument("--drop", nargs="*", default=[], help="member names to leave out (e.g. off-fold or suspect members)")
    ap.add_argument("--parent", default=None)
    ap.add_argument("--notes", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--solver", default="sklearn", choices=["sklearn", "newton"],
                    help="newton: exact damped-Newton L2 LR (sklearn's newton-cholesky falls back to lbfgs here)")
    ap.add_argument("--cs", type=float, nargs="+", default=None, help=f"C grid for the inner CV (default {CS})")
    ap.add_argument("--auc-refine", type=float, nargs="*", default=None,
                    help="AUC-direct refinement strengths to try by inner CV (alongside plain LR)")
    ap.add_argument("--l3", nargs="*", default=[],
                    help="level 3: ledger ids fitted together with the level-2 stack score (its inner OOF on the outer "
                         "training rows, refit per inner fold at the outer fold's C), C by inner CV")
    args = ap.parse_args()
    SOLVER = args.solver
    if args.cs:
        CS = sorted(args.cs)
    t0 = time.time()

    y = pd.read_csv("data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy().astype(int)
    ids_test = pd.read_csv("data/test.csv", usecols=["id"])["id"].to_numpy()
    folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
    check_folds(folds, y, args.add)

    members = []
    for eid in args.own:
        members.append((f"own_{eid}", Path("artifacts") / eid / "oof.npy", Path("artifacts") / eid / "test.npy"))
    for s in SETS[args.members_set] + args.add:
        members += PUBLIC[s]
    unknown = set(args.drop) - {m[0] for m in members}
    assert not unknown, f"--drop names not among the members: {sorted(unknown)}"
    members = [m for m in members if m[0] not in args.drop]
    names, Xo, Xt = [], [], []
    for name, fo, ft in members:
        o, t = load_pred(fo).astype(np.float64), load_pred(ft).astype(np.float64)
        assert o.shape == (len(y),) and t.shape == (len(ids_test),), (name, o.shape, t.shape)
        names.append(name)
        Xo.append(logit_rank(o))
        Xt.append(logit_rank(t))
    Xo, Xt = np.column_stack(Xo), np.column_stack(Xt)
    mu, sd = Xo.mean(0), Xo.std(0)
    Xo, Xt = (Xo - mu) / sd, (Xt - mu) / sd
    print(f"{len(names)} members | best single OOF AUC "
          f"{max(roc_auc_score(y, Xo[:, j]) for j in range(Xo.shape[1])):.5f} | {time.time() - t0:.0f}s", flush=True)

    oof = np.zeros(len(y))
    fold_scores, chosen, lams = [], [], []
    l2_inner = {}
    outer = sorted(np.unique(folds))[: 1 if args.smoke else None]
    for k in outer:
        tr, va = folds != k, folds == k
        C, sc = choose_c(Xo[tr], y[tr], folds[tr])
        lam, sl = None, {}
        if args.auc_refine is not None:
            lam, sl = choose_lam(Xo[tr], y[tr], folds[tr], C, args.auc_refine)
        score_fn, _ = refined_scores(Xo[tr], y[tr], C, lam)
        oof[va] = score_fn(Xo[va])
        if args.l3:  # level-2 score on the outer training rows, each inner fold predicted by a fit that never saw it
            inner = np.zeros(len(y))
            for j in np.unique(folds[tr]):
                fit = tr & (folds != j)
                inner[folds == j] = refined_scores(Xo[fit], y[fit], C, lam)[0](Xo[folds == j])
            l2_inner[k] = inner
        fold_scores.append(roc_auc_score(y[va], oof[va]))
        chosen.append(C)
        lams.append(lam)
        print(f"  outer fold {k}: C={C} (inner {', '.join(f'{c}:{s:.5f}' for c, s in sc.items())})"
              + (f" lam={lam} (inner {', '.join(f'{a}:{s:.6f}' for a, s in sl.items())})" if sl else "")
              + f" AUC {fold_scores[-1]:.5f} | {time.time() - t0:.0f}s", flush=True)
    mask = np.isin(folds, outer)
    cv = roc_auc_score(y[mask], oof[mask])
    print(f"[{args.name}] nested stack CV {cv:.5f} +/- {np.std(fold_scores):.5f} | folds "
          + " ".join(f"{s:.5f}" for s in fold_scores))
    if args.l3:
        L, Lt = [], []
        for eid in args.l3:
            o = np.load(Path("artifacts") / eid / "oof.npy").astype(np.float64)
            t = np.load(Path("artifacts") / eid / "test.npy").astype(np.float64)
            L.append(logit_rank(o)); Lt.append(logit_rank(t))
        L, Lt = np.column_stack(L), np.column_stack(Lt)
        lm, ls = L.mean(0), L.std(0)
        L, Lt = (L - lm) / ls, (Lt - lm) / ls
        l2_oof, oof3, fs3, c3 = oof.copy(), np.zeros(len(y)), [], []
        for k in outer:
            tr, va = folds != k, folds == k
            Ztr = np.column_stack([l2_inner[k][tr], L[tr]])
            C3, sc3 = choose_c(Ztr, y[tr], folds[tr])
            oof3[va] = fit_lr(Ztr, y[tr], C3).decision_function(np.column_stack([l2_oof[va], L[va]]))
            fs3.append(roc_auc_score(y[va], oof3[va])); c3.append(C3)
            print(f"  L3 outer fold {k}: C={C3} (inner {', '.join(f'{c}:{v:.5f}' for c, v in sc3.items())}) "
                  f"AUC {fs3[-1]:.5f} (L2 {fold_scores[outer.index(k)]:.5f}) | {time.time() - t0:.0f}s", flush=True)
        cv3 = roc_auc_score(y[mask], oof3[mask])
        print(f"[{args.name}] level-3 nested CV {cv3:.5f} (L2 {cv:.5f}) | folds " + " ".join(f"{v:.5f}" for v in fs3))
    if args.smoke:
        print("smoke OK (not logged)")
        return

    C_all, _ = choose_c(Xo, y, folds)
    lam_all = choose_lam(Xo, y, folds, C_all, args.auc_refine)[0] if args.auc_refine is not None else None
    score_fn, coef = refined_scores(Xo, y, C_all, lam_all)
    test_pred = score_fn(Xt)
    w = dict(zip(names, map(float, coef)))
    print("final C", C_all, "lam", lam_all, "| weights:",
          ", ".join(f"{n}:{v:+.3f}" for n, v in sorted(w.items(), key=lambda x: -abs(x[1]))))
    if args.l3:  # level 3 on all rows: the level-2 nested OOF (honest for every row) + the l3 members
        Z = np.column_stack([l2_oof, L])
        C3_all, _ = choose_c(Z, y, folds)
        m3 = fit_lr(Z, y, C3_all)
        test_pred = m3.decision_function(np.column_stack([test_pred, Lt]))
        w3 = dict(zip(["level2"] + [f"l3_{e}" for e in args.l3], map(float, m3.coef_[0])))
        print("level-3 C", C3_all, "| weights:", ", ".join(f"{n}:{v:+.3f}" for n, v in w3.items()))
        w = {"level2": w, "level3": w3, "C3_outer": c3, "C3_final": C3_all}
        cv, fold_scores, oof = cv3, fs3, oof3

    rec = Ledger().log(
        args.name, cv, fold_scores=fold_scores, model="stack_logreg",
        params={"members_set": args.members_set, "add": args.add, "drop": args.drop, "own": args.own, "l3": args.l3, "C_outer": chosen, "C_final": C_all,
                "transform": "logit_rank", "solver": "newton" if SOLVER == "newton" else "newton-cholesky",
                "C_grid": CS, "auc_refine": args.auc_refine, "lam_outer": lams, "lam_final": lam_all, "weights": w},
        features=names, notes=args.notes, oof=oof, test_pred=test_pred, parent=args.parent,
        runtime_s=round(time.time() - t0, 1), tags=["stack", "public-banks"] if args.members_set != "own" else ["stack"],
    )
    Path("subs").mkdir(exist_ok=True)
    out = Path("subs") / f"{rec['id']}.csv"
    pd.DataFrame({"id": ids_test, "is_fraud": 1 / (1 + np.exp(-test_pred))}).to_csv(out, index=False)
    Ledger().update(rec["id"], submission=str(out))
    print(f"logged {rec['id']} -> {out}")


if __name__ == "__main__":
    main()
