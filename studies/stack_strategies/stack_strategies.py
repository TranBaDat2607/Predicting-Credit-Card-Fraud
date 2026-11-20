"""Stacking-strategy search over the exact 0023 member pool (2026-11-18).

Every strategy is nested like src/stack.py: in outer fold k its hyperparameters are chosen by inner CV over the four
training folds (whole outer folds as inner folds), it is refitted on those four folds and it scores fold k, which it
never saw. Every logistic fit is solved to its optimum by damped Newton (float64, relative objective change < 1e-11).
sklearn's newton-cholesky, which 0023 used, stops ~1 objective unit short on these collinear members, and where it
stops depends on the BLAS thread count: up to -2.5u fold AUC (solver_check.py). So each strategy is compared with
`base` (the 0023 recipe solved exactly) as well as with the logged 0023.

Pools: 'full' = 0023's 108 members; 'nowide' = without goodpjw2008's two wide stacks (robustness check; ref 0034).
    python work/dm/stack_strategies.py --pool full --strategies base,shrink_mean,...
-> work/dm/strat/<pool>_<strategy>.npz (oof, fold_scores, info JSON; base also keeps its inner-CV margins)
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

ROOT = "/home/nammovuivui/playground-series-s6e11"
OUT = f"{ROOT}/work/dm/strat"
CS = [0.003, 0.01, 0.03, 0.1, 1.0]          # 0023's grid
WIDE = ["ser_wide_lm_stack", "ser_wide_stack"]
REF = {"full": "0023_stack-pub-all-q17-nosameer", "nowide": "0034_stack-0023-nowide"}


def family(n):
    if n.startswith("lm_"): return "lm"
    if n.startswith("ser_wide"): return "wide"
    if "ebm" in n: return "ebm"
    if "glm" in n: return "glm"
    if "realmlp" in n or "gpdvae" in n: return "nn"
    if "tabpfn" in n: return "tabpfn"
    return "gbdt"


def load(pool):
    z = np.load(f"{ROOT}/work/dm/stack0023_cache.npz")
    r = np.load(f"{ROOT}/work/dm/stack0023_raw.npz")
    names = list(z["names"]); keep = [i for i, n in enumerate(names) if pool == "full" or n not in WIDE]
    return dict(Xo=z["Xo"][:, keep], Ro=r["Ro"][:, keep], names=[names[i] for i in keep],
                y=z["y"].astype(np.float64), folds=z["folds"], views={})


def zs(A):
    A = np.asarray(A, np.float64)
    return (A - A.mean(0)) / (A.std(0) + 1e-12)


def view(D, v):
    """label-free member transforms, all z-scored on the OOF rows (the test side gets the same map)."""
    if v in D["views"]: return D["views"][v]
    Xo, Ro, f = D["Xo"], D["Ro"], D["folds"]
    if v == "lr":                                   # 0023: logit of the global rank
        X = zs(Xo)
    elif v == "rank":
        X = zs(np.column_stack([rankdata(Xo[:, j]) for j in range(Xo.shape[1])]))
    elif v == "gauss":                              # probit of the global rank (lighter tails than logit)
        n = len(f); X = zs(norm.ppf((np.column_stack([rankdata(Xo[:, j]) for j in range(Xo.shape[1])]) - 0.5) / n))
    elif v == "raw":                                # member's own logit / score scale
        X = np.clip(zs(Ro), -10, 10)
    elif v == "foldrank":                           # logit-rank within each fold (fold models' scale shifts removed)
        X = np.empty(Xo.shape, np.float64)
        for k in np.unique(f):
            m = f == k; n = m.sum()
            for j in range(Xo.shape[1]):
                X[m, j] = logit((rankdata(Xo[m, j]) - 0.5) / n)
        X = zs(X)
    elif v == "two":
        X = np.hstack([view(D, "lr"), view(D, "rank")])
    elif v == "fam":
        L = view(D, "lr"); fams = sorted(set(map(family, D["names"])))
        X = zs(np.column_stack([L[:, [i for i, n in enumerate(D["names"]) if family(n) == fa]].mean(1) for fa in fams]))
        D["fam_names"] = fams
    D["views"][v] = X
    return X


def penalty(D, pen, k):
    I = np.eye(k)
    if pen == "l2": return I                                        # shrink every weight toward 0 (0023)
    if pen == "mean": return I - np.ones((k, k)) / k                # shrink toward the common weight
    if pen == "family":                                             # shrink toward the member's family weight
        fam = np.array([family(n) for n in D["names"]]); B = np.zeros((k, k))
        for fa in set(fam):
            idx = np.where(fam == fa)[0]; B[np.ix_(idx, idx)] = 1.0 / len(idx)
        return I - B
    if pen == "anchor":                                             # wide_lm stack weight left free
        P = I.copy(); i = D["names"].index("ser_wide_lm_stack"); P[i, i] = 0.0; return P
    raise ValueError(pen)


# ------------------------------------------------------------------ exact solver
def newton(X, y, P, sw=None, w0=None, b0=None, nonneg=False, iters=100, tol=1e-11):
    """argmin sum sw*logloss(y, Xw+b) + 0.5 w'Pw (intercept free), damped (projected, if nonneg) Newton."""
    n, k = X.shape
    sw = np.ones(n) if sw is None else sw
    w = np.zeros(k) if w0 is None else (np.maximum(w0, 0) if nonneg else w0.copy())
    b = logit(np.sum(sw * y) / np.sum(sw)) if b0 is None else b0

    def fval(w, b):
        z = X @ w + b
        return np.sum(sw * (np.logaddexp(0.0, z) - y * z)) + 0.5 * (w @ (P @ w)), z

    f, z = fval(w, b)
    for it in range(1, iters + 1):
        p = expit(z); r = sw * (p - y); s = sw * p * (1.0 - p)
        g = np.r_[X.T @ r + P @ w, r.sum()]
        Xs = X * s[:, None]
        H = np.empty((k + 1, k + 1))
        H[:k, :k] = X.T @ Xs + P
        H[:k, k] = H[k, :k] = Xs.sum(0); H[k, k] = s.sum()
        del Xs
        H[np.diag_indices(k + 1)] += 1e-9
        free = np.ones(k + 1, bool)
        if nonneg: free[:k] = ~((w <= 0) & (g[:k] > 0))
        step = np.zeros(k + 1); step[free] = np.linalg.solve(H[np.ix_(free, free)], g[free])
        t = 1.0
        while True:
            wn, bn = w - t * step[:k], b - t * step[k]
            if nonneg: wn = np.maximum(wn, 0.0)
            fn, zn = fval(wn, bn)
            if fn <= f - 1e-4 * (g[:k] @ (w - wn) + g[k] * (b - bn)) or t < 1e-12: break
            t *= 0.5
        w, b, f_old, f, z = wn, bn, f, fn, zn
        if f_old - f < tol * max(1.0, abs(f)): break
    return w, b, it, f


def kkt_violation(X, y, P, w, b, sw=None):
    sw = np.ones(len(y)) if sw is None else sw
    g = X.T @ (sw * (expit(X @ w + b) - y)) + P @ w
    viol = np.where(w > 0, np.abs(g), np.maximum(-g, 0))      # nonneg KKT: g=0 on support, g>=0 at the bound
    return float(viol.max() / len(y))


def lr_nested(X, y, f, tr, va, Pu, grid, sw=None, nonneg=False):
    """inner CV over C (warm starts along the grid), refit with the best C on all training rows."""
    Xtr, ytr, ftr = X[tr], y[tr], f[tr]; swtr = None if sw is None else sw[tr]
    inner = {C: np.zeros(len(ytr)) for C in grid}
    for j in np.unique(ftr):
        m = ftr == j; Xa = Xtr[~m]; w0 = b0 = None
        for C in sorted(grid):
            w0, b0, _, _ = newton(Xa, ytr[~m], Pu / C, None if swtr is None else swtr[~m], w0, b0, nonneg)
            inner[C][m] = Xtr[m] @ w0 + b0
        del Xa
    aucs = {C: roc_auc_score(ytr, inner[C]) for C in grid}
    Cb = max(aucs, key=aucs.get)
    w, b, it, fobj = newton(Xtr, ytr, Pu / Cb, swtr, None, None, nonneg)
    info = {"C": Cb, "inner": {str(c): round(a, 6) for c, a in aucs.items()}, "newton_it": it,
            "n_neg_w": int((w < 0).sum()), "n_zero_w": int((w == 0).sum())}
    if nonneg: info["kkt"] = kkt_violation(Xtr, ytr, Pu / Cb, w, b, swtr)
    return X[va] @ w + b, info, w, inner[Cb]


def top(names, w, n=5):
    o = np.argsort(-np.abs(w))[:n]
    return {names[i]: round(float(w[i]), 3) for i in o}


# ------------------------------------------------------------------ strategies: run(D, k, tr, va) -> (scores_va, info)
def S_lr(v, pen="l2", grid=CS, balanced=False, nonneg=False, keep_inner=False):
    def run(D, k, tr, va):
        X = view(D, v); y = D["y"]
        sw = None
        if balanced:
            ytr = y[tr]; wp, wn = len(ytr) / (2 * ytr.sum()), len(ytr) / (2 * (len(ytr) - ytr.sum()))
            sw = np.where(y == 1, wp, wn)
        s, info, w, inner = lr_nested(X, y, D["folds"], tr, va, penalty(D, pen, X.shape[1]), grid, sw, nonneg)
        names = D["fam_names"] if v == "fam" else (D["names"] if X.shape[1] == len(D["names"]) else
                                                    [f"{n}|{t}" for t in ("lr", "rank") for n in D["names"]])
        info["top"] = top(names, w)
        if keep_inner: D.setdefault("inner_base", {})[k] = inner
        return s, info
    return run


def S_mean_all(D, k, tr, va):
    return view(D, "lr")[va].mean(1), {}


def S_cbag_on(v):
    """equal average of the fits at every C of 0023's grid (each fold's margins z-scored over that fold): no C choice."""
    def run(D, k, tr, va):
        X, y = view(D, v), D["y"]; P = np.eye(X.shape[1]); out = 0; w0 = b0 = None
        for C in sorted(CS):
            w0, b0, _, _ = newton(X[tr], y[tr], P / C, None, w0, b0)
            s = X[va] @ w0 + b0; out = out + (s - s.mean()) / s.std()
        return out / len(CS), {}
    return run


S_cbag = S_cbag_on("lr")


def S_lda(D, k, tr, va):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    X, y = view(D, "lr"), D["y"]
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X[tr], y[tr])
    return m.decision_function(X[va]), {}


def S_ridge(D, k, tr, va):
    X, y, f = view(D, "lr"), D["y"], D["folds"]

    def fit(a, Xa, ya):
        mu = Xa.mean(0); A = Xa - mu
        return mu, np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T @ (ya - ya.mean()))
    grid = [1e1, 1e3, 1e4, 1e5, 1e6]; Xtr, ytr, ftr = X[tr], y[tr], f[tr]; inner = {a: np.zeros(len(ytr)) for a in grid}
    for j in np.unique(ftr):
        m = ftr == j
        for a in grid:
            mu, w = fit(a, Xtr[~m], ytr[~m]); inner[a][m] = (Xtr[m] - mu) @ w
    aucs = {a: roc_auc_score(ytr, inner[a]) for a in grid}; ab = max(aucs, key=aucs.get)
    mu, w = fit(ab, Xtr, ytr)
    return (X[va] - mu) @ w, {"alpha": ab}


def S_pca(D, k, tr, va):
    X, y, f = view(D, "lr"), D["y"], D["folds"]
    mu = X[tr].mean(0); _, U = np.linalg.eigh(np.cov((X[tr][::3] - mu).T)); U = U[:, ::-1]
    Z = (X - mu) @ U
    grid = [5, 10, 20, 40, 80]; Ztr, ytr, ftr = Z[tr], y[tr], f[tr]; inner = {q: np.zeros(len(ytr)) for q in grid}
    for j in np.unique(ftr):
        m = ftr == j
        for q in grid:
            w, b, _, _ = newton(Ztr[~m][:, :q], ytr[~m], np.eye(q) / 1.0); inner[q][m] = Ztr[m][:, :q] @ w + b
    aucs = {q: roc_auc_score(ytr, inner[q]) for q in grid}; qb = max(aucs, key=aucs.get)
    w, b, _, _ = newton(Ztr[:, :qb], ytr, np.eye(qb))
    return Z[va][:, :qb] @ w + b, {"k": qb, "inner": {str(q): round(a, 6) for q, a in aucs.items()}}


def S_prune(D, k, tr, va):
    X, y, f = view(D, "lr"), D["y"], D["folds"]; Xtr, ytr, ftr = X[tr], y[tr], f[tr]
    auc = np.array([roc_auc_score(ytr, Xtr[:, j]) for j in range(X.shape[1])])
    R = np.corrcoef(Xtr[::7].T)

    def keep(th):
        kept = []
        for j in np.argsort(-auc):
            if all(abs(R[j, i]) <= th for i in kept): kept.append(j)
        return sorted(kept)
    grid = [(th, C) for th in [0.995, 0.998, 0.999] for C in [0.01, 0.03, 0.1]]
    inner = {g: np.zeros(len(ytr)) for g in grid}
    for j in np.unique(ftr):
        m = ftr == j
        for th in [0.995, 0.998, 0.999]:
            ks = keep(th); Xa = Xtr[~m][:, ks]; w0 = b0 = None
            for C in [0.01, 0.03, 0.1]:
                w0, b0, _, _ = newton(Xa, ytr[~m], np.eye(len(ks)) / C, None, w0, b0)
                inner[(th, C)][m] = Xtr[m][:, ks] @ w0 + b0
    aucs = {g: roc_auc_score(ytr, inner[g]) for g in grid}; (th, C) = max(aucs, key=aucs.get)
    ks = keep(th); w, b, _, _ = newton(Xtr[:, ks], ytr, np.eye(len(ks)) / C)
    return X[va][:, ks] @ w + b, {"thr": th, "C": C, "n_kept": len(ks)}


def fast_auc(pos, s):
    order = np.argsort(s, kind="quicksort"); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    npos = pos.sum(); return (r[pos].sum() - npos * (npos + 1) / 2) / (npos * (len(s) - npos))


def S_hill(D, k, tr, va):
    """Caruana with replacement: each step adds the member (re-adding one raises its weight) that maximises training
    AUC, even when nothing improves; returns the best prefix; stops after 25 steps without a new best (max 150)."""
    X = view(D, "lr").astype(np.float32); Xtr = X[tr]; pos = D["y"][tr] == 1
    counts = np.zeros(X.shape[1]); s = np.zeros(len(Xtr), np.float32); best, best_counts, last = -1.0, None, 0
    for step in range(150):
        aucs = np.array([fast_auc(pos, s + Xtr[:, j]) for j in range(X.shape[1])])
        j = int(aucs.argmax()); counts[j] += 1; s += Xtr[:, j]
        if aucs[j] > best + 1e-9: best, best_counts, last = aucs[j], counts.copy(), step
        if step - last >= 25: break
    w = best_counts / best_counts.sum()
    return X[va] @ w, {"steps": int(best_counts.sum()), "n_members": int((best_counts > 0).sum()),
                       "train_auc": round(best, 6), "top": top(D["names"], w)}


def S_hier(D, k, tr, va):
    """two-level stack: level 2 = one logistic stack per family (C by inner CV), level 3 = logistic stack over the
    family outputs (C by inner CV). Level 3 trains on inner-OOF family predictions (each training fold predicted by
    family stacks fitted on the other training folds) and scores fold k with family stacks fitted on all four."""
    X, y, f = view(D, "lr"), D["y"], D["folds"]; Xtr, ytr, ftr = X[tr], y[tr], f[tr]
    fam = np.array([family(n) for n in D["names"]]); fams = sorted(set(fam)); inner_f = np.unique(ftr)
    G2, G3 = [0.01, 0.03, 0.1, 1.0], [0.01, 0.1, 1.0, 10.0]
    Ftr, Fva, chosen = np.zeros((len(ytr), len(fams))), np.zeros((va.sum(), len(fams))), {}
    for c, fa in enumerate(fams):
        idx = np.where(fam == fa)[0]; Xf = Xtr[:, idx]; P = np.eye(len(idx))
        inner = {C: np.zeros(len(ytr)) for C in G2}
        for j in inner_f:
            m = ftr == j; w0 = b0 = None
            for C in G2:
                w0, b0, _, _ = newton(Xf[~m], ytr[~m], P / C, None, w0, b0); inner[C][m] = Xf[m] @ w0 + b0
        Cb = max(G2, key=lambda C: roc_auc_score(ytr, inner[C])); chosen[fa] = Cb
        Ftr[:, c] = inner[Cb]
        w, b, _, _ = newton(Xf, ytr, P / Cb); Fva[:, c] = X[va][:, idx] @ w + b
    mu, sd = Ftr.mean(0), Ftr.std(0); Ftr, Fva = (Ftr - mu) / sd, (Fva - mu) / sd
    inner3 = {C: np.zeros(len(ytr)) for C in G3}
    for j in inner_f:
        m = ftr == j
        for C in G3:
            w, b, _, _ = newton(Ftr[~m], ytr[~m], np.eye(len(fams)) / C); inner3[C][m] = Ftr[m] @ w + b
    C3 = max(G3, key=lambda C: roc_auc_score(ytr, inner3[C]))
    w, b, _, _ = newton(Ftr, ytr, np.eye(len(fams)) / C3)
    return Fva @ w + b, {"C_family": chosen, "C3": C3, "w3": dict(zip(fams, np.round(w, 3).tolist()))}


def S_best1(D, k, tr, va):
    """the single member with the best training AUC (nested 'pick the best model')."""
    X, y = view(D, "lr"), D["y"]
    a = [roc_auc_score(y[tr], X[tr, j]) for j in range(X.shape[1])]; j = int(np.argmax(a))
    return X[va, j], {"member": D["names"][j], "train_auc": round(a[j], 6)}


def S_resid_gbdt(D, k, tr, va):
    """LightGBM on the member columns, boosting from the exact base stack's margin (inner-CV margins on the training
    rows, the outer margin on fold k), rounds early-stopped on one training fold."""
    import lightgbm as lgb
    base = np.load(f"{OUT}/{D['pool']}_base.npz", allow_pickle=False)
    X, y, f = view(D, "lr").astype(np.float32), D["y"], D["folds"]
    m_tr = base[f"inner_{k}"]; m_va = base["oof"][va]
    ftr = f[tr]; es = ftr == [j for j in range(5) if j != k][0]
    Xtr, ytr = X[tr], y[tr]
    prm = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_data_in_leaf=1000, feature_fraction=0.5,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, metric="auc", verbose=-1, num_threads=6, seed=0)
    dtr = lgb.Dataset(Xtr[~es], ytr[~es], init_score=m_tr[~es])
    dva = lgb.Dataset(Xtr[es], ytr[es], init_score=m_tr[es], reference=dtr)
    b = lgb.train(prm, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False)])
    return m_va + b.predict(X[va], raw_score=True, num_iteration=b.best_iteration), {"rounds": b.best_iteration}


STRATS = {
    "base": S_lr("lr", keep_inner=True), "foldrank": S_lr("foldrank"), "gauss": S_lr("gauss"), "rank": S_lr("rank"),
    "raw": S_lr("raw"), "two_views": S_lr("two"),
    "shrink_mean": S_lr("lr", "mean", grid=[0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0]),
    "shrink_family": S_lr("lr", "family", grid=[0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0]),
    "anchor_widelm": S_lr("lr", "anchor"), "balanced": S_lr("lr", balanced=True), "nonneg": S_lr("lr", nonneg=True),
    "family_only": S_lr("fam", grid=[0.01, 1.0, 100.0]), "mean_all": S_mean_all, "cbag": S_cbag, "lda": S_lda,
    "ridge": S_ridge, "pca": S_pca, "prune_dups": S_prune, "hill": S_hill, "resid_gbdt": S_resid_gbdt,
    "best1": S_best1, "gauss_cbag": S_cbag_on("gauss"), "hier": S_hier}


def fold_auc(y, f, p):
    return np.array([roc_auc_score(y[f == k], p[f == k]) for k in range(5)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="full", choices=["full", "nowide"])
    ap.add_argument("--strategies", required=True)
    a = ap.parse_args()
    D = load(a.pool); D["pool"] = a.pool; y, folds = D["y"], D["folds"]
    ref = np.load(f"{ROOT}/artifacts/{REF[a.pool]}/oof.npy"); rf = fold_auc(y, folds, ref)
    os.makedirs(OUT, exist_ok=True)
    for s in a.strategies.split(","):
        t0 = time.time(); oof = np.zeros(len(y)); infos = []
        for k in range(5):
            tr, va = folds != k, folds == k
            sc, info = STRATS[s](D, k, tr, va)
            oof[va] = sc; infos.append(info)
        fs = fold_auc(y, folds, oof)
        extra = {f"inner_{k}": v.astype(np.float32) for k, v in D.pop("inner_base", {}).items()}
        np.savez(f"{OUT}/{a.pool}_{s}.npz", oof=oof, fold_scores=fs, info=json.dumps(infos, default=str), **extra)
        line = f"[{a.pool}] {s:14s} pooled {roc_auc_score(y, oof):.6f}"
        for lab, r in [(REF[a.pool][:4], rf)] + ([("base", np.load(f"{OUT}/{a.pool}_base.npz")["fold_scores"])]
                                               if os.path.exists(f"{OUT}/{a.pool}_base.npz") and s != "base" else []):
            d = fs - r; t = d.mean() / (d.std(ddof=1) / np.sqrt(5) + 1e-12)
            line += f" | vs {lab} {d.mean()*1e5:+6.2f}u t={t:+5.2f} {int((d > 0).sum())}/5 [" + " ".join(f"{x*1e5:+.1f}" for x in d) + "]"
        print(line + f" | {time.time()-t0:.0f}s | {json.dumps(infos[0], default=str)[:220]}", flush=True)
        for v in [v for v in D["views"] if v != "lr"]:
            del D["views"][v]


if __name__ == "__main__":
    main()
