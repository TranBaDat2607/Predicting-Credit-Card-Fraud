"""Do the four public LMs in the 0052 stack already cover what a target-first LM can add? (README.md)

    python studies/lm_coverage/lm_coverage.py stack    # exact 0052-recipe refits over LM subsets, both pools (resumable)
    python studies/lm_coverage/lm_coverage.py report   # A-C below (minutes) + D from the stack results

LMs on all five folds: the four public members of 0023 (megayak and goodpjw2008's seed-7 rerun: GPT-2 small, compact
format; masaya and goodpjw2008's seed 2026: GPT-2 small, natural text) and our own s11 (0016: compact, T4 fp16) and n42
(0103: distilgpt2, natural). Per-order arrays on some folds only: s42 (compact, seed 42, folds 0-1), s12 (fold 0),
m42 (GPT-2 medium, folds 0-1).

A. Single models: AUC, rank correlation, the AUC of the average of k LMs over all subsets, and its 1/k extrapolation
   (the infinite-seed average); the compact-seed curve on folds 0-1 with up to five seeds.
B. Order noise: AUC of the log-sum-exp over k of the K=10 scored column orders, k = 1..10, and its 1/k extrapolation.
C. What is left of each LM once the rest of the pool is known: OLS of its logit-rank on the 104 non-LM members (R^2),
   the correlation of these residuals between LMs, and the Spearman-Brown reliability of the k-LM residual average.
D. Stack value: the 0052 recipe (C-bag of exact-Newton L2 logistic fits at 0023's five C over logit-rank z members,
   outer 5-fold) refitted on the 104 non-LM members plus every subset of the six LMs (64 configs), and on the clean
   pool (no goodpjw2008 wide stacks) for 15 of them. G(T) = gain of subset T over no LM; G(k) its mean over the
   subsets of size k; M(k) = mean gain of adding one more LM to a k-subset. Fit G(k) = G_inf * k r / (1 + (k-1) r):
   if more LMs only average out seed noise, r is the residual correlation of C and G_inf the infinite-seed ceiling.
"""
import itertools, json, os, sys, time

import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "studies/stack_strategies"))
sys.path.insert(0, os.path.join(ROOT, "studies/lm_generator"))
from stack_strategies import CS, newton  # noqa: E402  (exact solver, 0023's C grid)
from probe_member import logit_rank, lse, paired  # noqa: E402

U = 1e5
PUB = ["lm_megayak", "lm_compact_s7", "lm_gpt2_masaya", "lm_gpt2_s2026"]
OWN = {"own_s11": "0016_lm-tf-s11", "own_n42": "0103_lm-n42"}
LMS = PUB + list(OWN)
SHORT = {"lm_megayak": "megayak", "lm_compact_s7": "s7", "lm_gpt2_masaya": "masaya", "lm_gpt2_s2026": "s2026",
         "own_s11": "s11", "own_n42": "n42"}
FMT = {"megayak": "compact", "s7": "compact", "s11": "compact", "s42": "compact", "s12": "compact",
       "masaya": "natural", "s2026": "natural", "n42": "natural-distil", "m42": "compact-medium"}
WIDE = ["ser_wide_lm_stack", "ser_wide_stack"]
OUT = os.path.join(ROOT, "work/lm_coverage")
EXT = os.path.join(ROOT, "data/ext")
LMST = os.path.join(ROOT, "work/lmstate")
PER_ORDER = {  # run -> {fold: [n_fold, K=10, 2] log p(row | y) under each label}
    "s11": {0: f"{EXT}/kout-lm-tf-s11-a/lm/out/s11_g0/oof_0.npy", 1: f"{EXT}/kout-lm-tf-s11-a/lm/out/s11_g1/oof_1.npy",
            2: f"{EXT}/kout-lm-tf-s11-b/lm/out/s11_g0/oof_2.npy", 3: f"{EXT}/kout-lm-tf-s11-b/lm/out/s11_g1/oof_3.npy",
            4: f"{EXT}/kout-lm-tf-s11-c/lm/out/s11_g0/oof_4.npy"},
    "n42": {0: f"{LMST}/s6e11-lm-n42-f01/lm/out/n42/oof_0.npy", 1: f"{LMST}/s6e11-lm-n42-f01/lm/out/n42/oof_1.npy",
            2: f"{LMST}/s6e11-lm-n42-f23/lm/out/n42/oof_2.npy", 3: f"{LMST}/s6e11-lm-n42-f23/lm/out/n42/oof_3.npy",
            4: f"{LMST}/s6e11-lm-n42-f4t/lm/out/n42/oof_4.npy"},
    "s42": {0: f"{LMST}/s6e11-lm-s42-f01/lm/out/s42/oof_0.npy", 1: f"{LMST}/s6e11-lm-s42-f01/lm/out/s42/oof_1.npy"},
    "s12": {0: f"{EXT}/kout-lm-tf-s11-c/lm/out/s12_g1/oof_0.npy"},
    "m42": {0: f"{LMST}/s6e11-lm-m42-f01-r2/lm/out/m42/oof_0.npy", 1: f"{LMST}/s6e11-lm-m42-f01-r2/lm/out/m42/oof_1.npy"},
}


def load():
    """0023's member matrix + the two own LMs, every column logit-rank z-scored over the OOF rows (as stack_plus.py)."""
    z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
    names = [str(n) for n in z["names"]]
    cols = [z["Xo"].astype(np.float64)]
    for tag, mid in OWN.items():
        cols.append(logit_rank(np.load(os.path.join(ROOT, "artifacts", mid, "oof.npy")).astype(np.float64))[:, None])
        names.append(tag)
    X = np.column_stack(cols)
    del cols
    X -= X.mean(0)
    X /= X.std(0)
    return X, names, z["y"].astype(np.float64), z["folds"]


def bits(subset):
    return "".join("1" if n in subset else "0" for n in LMS)


def configs():
    """(pool, subset) in the order they run: full pool, every subset by size; then the clean pool's 15."""
    out = [("full", ()), ("full", tuple(PUB))]          # the second reproduces 0052: checks the warm-started solver
    out += [("full", s) for k in range(1, len(LMS) + 1) for s in itertools.combinations(LMS, k) if s != tuple(PUB)]
    clean =[()] + [(n,) for n in LMS] + [tuple(PUB)] + list(itertools.combinations(LMS, 5)) + [tuple(LMS)]
    return out + [("clean", s) for s in clean]


def cbag_ws(Xtr, ytr, Xva, init):
    """0052's C-bag (fold-z-scored margins of the exact fits at every C, averaged); warm start per C from `init`."""
    P = np.eye(Xtr.shape[1]); out = 0.0; w0 = b0 = None; sols = {}; its = 0
    for C in sorted(CS):
        if init is not None:
            w0, b0 = init[C]
        w0, b0, it, _ = newton(Xtr, ytr, P / C, None, w0, b0)
        its += it; sols[C] = (w0, b0)
        s = Xva @ w0 + b0
        out = out + (s - s.mean()) / s.std()
    return out / len(CS), sols, its


def run_stack():
    os.makedirs(OUT, exist_ok=True)
    X, names, y, folds = load()
    idx = {n: i for i, n in enumerate(names)}
    base = {"full": [n for n in names if n not in LMS]}
    base["clean"] = [n for n in base["full"] if n not in WIDE]
    assert len(base["full"]) == 104 and len(base["clean"]) == 102, (len(base["full"]), len(base["clean"]))
    fidx = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
    log = os.path.join(OUT, "stack_subsets.jsonl")
    done = {(r["pool"], r["bits"]) for r in map(json.loads, open(log))} if os.path.exists(log) else set()
    sols = {}  # (pool, frozenset) -> fold -> C -> ({name: w}, b): warm starts for supersets
    for pool, subset in configs():
        key = (pool, bits(subset))
        if key in done:
            continue
        cols = base[pool] + list(subset)
        parent = max((s for s in sols if s[0] == pool and s[1] <= frozenset(subset)), key=lambda s: len(s[1]), default=None)
        t0 = time.time(); oof = np.zeros(len(y)); aucs = []; its = 0; mine = {}
        for k, (tr, va) in enumerate(fidx):
            init = None
            if parent is not None:
                init = {C: (np.array([wd.get(n, 0.0) for n in cols]), b) for C, (wd, b) in sols[parent][k].items()}
            Xtr = X[np.ix_(tr, [idx[n] for n in cols])]
            Xva = X[np.ix_(va, [idx[n] for n in cols])]
            s, sk, it = cbag_ws(Xtr, y[tr], Xva, init)
            del Xtr
            oof[va] = s; its += it; aucs.append(roc_auc_score(y[va], s))
            mine[k] = {C: (dict(zip(cols, w)), b) for C, (w, b) in sk.items()}
        sols[(pool, frozenset(subset))] = mine
        np.save(os.path.join(OUT, f"oof_{pool}_{key[1]}.npy"), oof.astype(np.float32))
        rec = dict(pool=pool, bits=key[1], subset=[SHORT[n] for n in subset], k=len(subset), fold_auc=aucs,
                   mean_auc=float(np.mean(aucs)), newton_iters=its, sec=round(time.time() - t0, 1))
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{pool:5s} {key[1]} k={len(subset)} mean fold AUC {np.mean(aucs):.6f}  {its} Newton steps, "
              f"{time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------- report

def inv_k(k, a, b):
    return a - b / k


def sb(k, g, r):
    return g * k * r / (1 + (k - 1) * r)


def fit_inv_k(ks, vals):
    (a, b), _ = curve_fit(inv_k, np.asarray(ks, float), np.asarray(vals, float), p0=(max(vals), 0.0))
    return a, b


def zcol(v):
    return (v - v.mean()) / v.std()


def part_a(X, names, y, folds):
    print("\n=== A. Single LMs and averages of k LMs (fold-mean AUC; u = 1e-5) ===")
    L = {SHORT[n]: X[:, names.index(n)] for n in LMS}
    tags = list(L)
    per = {t: [roc_auc_score(y[folds == k], L[t][folds == k]) for k in range(5)] for t in tags}
    for t in tags:
        print(f"  {t:8s} ({FMT[t]:14s}) fold AUC " + " ".join(f"{a:.5f}" for a in per[t]) + f"  mean {np.mean(per[t]):.5f}")
    print("  rank correlation (Pearson of logit-rank z, within fold, fold mean):")
    R = np.zeros((6, 6))
    for k in range(5):
        R += np.corrcoef(np.column_stack([L[t][folds == k] for t in tags]).T) / 5
    print("           " + " ".join(f"{t:>8s}" for t in tags))
    for i, t in enumerate(tags):
        print(f"  {t:8s} " + " ".join(f"{R[i, j]:8.4f}" for j in range(6)))
    res = {}
    for k in range(1, 7):
        vals = []
        for S in itertools.combinations(tags, k):
            avg = np.mean([L[t] for t in S], 0)
            vals.append(np.mean([roc_auc_score(y[folds == f], avg[folds == f]) for f in range(5)]))
        res[k] = vals
    pub = np.mean([L[t] for t in ["megayak", "s7", "masaya", "s2026"]], 0)
    a_pub = np.mean([roc_auc_score(y[folds == f], pub[folds == f]) for f in range(5)])
    print("  average of k LMs (z logit-rank), mean over the subsets of size k:")
    for k, v in res.items():
        print(f"    k={k}: {np.mean(v):.5f}  (subsets {len(v)}, range {min(v):.5f}-{max(v):.5f})")
    a_inf, b = fit_inv_k(list(res), [np.mean(v) for v in res.values()])
    print(f"  fit AUC(k) = A_inf - b/k: A_inf {a_inf:.5f}, b {b * U:.1f}u -> 4 public LMs {a_pub:.5f}, all 6 "
          f"{np.mean(res[6]):.5f}; infinite average {(a_inf - a_pub) * U:+.1f}u over the 4 public")
    return dict(per=per, R=R.tolist(), avg_k={k: float(np.mean(v)) for k, v in res.items()}, a_inf=a_inf, a_pub=a_pub)


def lo_of(ll, sel=None):
    ll = ll if sel is None else ll[:, sel]
    return lse(ll[:, :, 1], 1) - lse(ll[:, :, 0], 1)


def part_a2(X, names, y, folds):
    """Compact GPT-2 small seeds on folds 0-1: megayak, s7, s11, s42 (+ s12 on fold 0)."""
    print("\n=== A2. Compact GPT-2 small seeds on folds 0-1: AUC of the average of k seeds ===")
    out = {}
    for f in (0, 1):
        m = folds == f
        S = {"megayak": X[m, names.index("lm_megayak")], "s7": X[m, names.index("lm_compact_s7")],
             "s11": X[m, names.index("own_s11")]}
        for run in ("s42", "s12"):
            if f in PER_ORDER[run]:
                S[run] = logit_rank(lo_of(np.load(PER_ORDER[run][f]).astype(np.float64)))
        S = {t: zcol(logit_rank(v)) for t, v in S.items()}
        yk = y[m]
        curve = {}
        for k in range(1, len(S) + 1):
            curve[k] = float(np.mean([roc_auc_score(yk, np.mean([S[t] for t in c], 0))
                                      for c in itertools.combinations(S, k)]))
        a_inf, b = fit_inv_k(list(curve), list(curve.values()))
        print(f"  fold {f} ({', '.join(S)}): " + "  ".join(f"k={k} {v:.5f}" for k, v in curve.items())
              + f"  | A_inf {a_inf:.5f}: {(a_inf - curve[len(S)]) * U:+.1f}u over all {len(S)}")
        out[f] = dict(seeds=list(S), curve=curve, a_inf=a_inf)
    return out


def part_b(y, folds, reps=12):
    print("\n=== B. Order noise: AUC of the log-sum-exp over k of the 10 scored column orders ===")
    rng = np.random.default_rng(0)
    out = {}
    for run, fl in PER_ORDER.items():
        rows = []
        for f, p in fl.items():
            ll = np.load(p).astype(np.float64)
            yk = y[folds == f]
            assert ll.shape[0] == len(yk) and ll.shape[1] == 10, (run, f, ll.shape)
            curve = []
            for k in range(1, 11):
                draws = [rng.choice(10, k, replace=False) for _ in range(1 if k == 10 else reps)]
                curve.append(np.mean([roc_auc_score(yk, lo_of(ll, d)) for d in draws]))
            a_inf, _ = fit_inv_k(range(1, 11), curve)
            rows.append((f, curve, a_inf))
        c = np.mean([r[1] for r in rows], 0); g = np.mean([r[2] - r[1][-1] for r in rows])
        print(f"  {run:4s} folds {[r[0] for r in rows]}: k=1 {c[0]:.5f}  k=2 {c[1]:.5f}  k=5 {c[4]:.5f}  k=10 {c[9]:.5f}"
              f"  | 1->10 orders {(c[9] - c[0]) * U:+.1f}u, 10->inf (1/k fit) {g * U:+.1f}u")
        out[run] = dict(curve=c.tolist(), inf_gain=float(g))
    return out


def ols_resid(B, v):
    A = np.column_stack([np.ones(len(v)), B])
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    r = v - A @ coef
    return r, 1 - r.var() / v.var()


def part_c(X, names, y, folds, pool="full"):
    base = [i for i, n in enumerate(names) if n not in LMS and (pool == "full" or n not in WIDE)]
    print(f"\n=== C ({pool} pool). Each LM once the {len(base)} non-LM members are known (OLS on logit-rank z, all OOF "
          "rows) ===")
    B = X[:, base]
    tags = [SHORT[n] for n in LMS]
    res, r2 = {}, {}
    for n in LMS:
        res[SHORT[n]], r2[SHORT[n]] = ols_resid(B, X[:, names.index(n)])
    r2_lm = {}
    for n in LMS:
        others = [names.index(m) for m in LMS if m != n]
        _, r2_lm[SHORT[n]] = ols_resid(np.column_stack([B, X[:, others]]), X[:, names.index(n)])
    for t in tags:
        print(f"  {t:8s} R^2 on the pool {r2[t]:.4f} (unique share {1 - r2[t]:.4f}); on the pool + the other 5 LMs "
              f"{r2_lm[t]:.4f} (unique {1 - r2_lm[t]:.4f})")
    Rr = np.corrcoef(np.column_stack([res[t] for t in tags]).T)
    print("  correlation of the residuals (the LM-specific parts):")
    print("           " + " ".join(f"{t:>8s}" for t in tags))
    for i, t in enumerate(tags):
        print(f"  {t:8s} " + " ".join(f"{Rr[i, j]:8.4f}" for j in range(6)))
    pairs = {"compact seeds (megayak, s7, s11)": [("megayak", "s7"), ("megayak", "s11"), ("s7", "s11")],
             "natural seeds (masaya, s2026)": [("masaya", "s2026")],
             "compact x natural GPT-2 small": [(a, b) for a in ("megayak", "s7", "s11") for b in ("masaya", "s2026")],
             "n42 (distilgpt2) x the other 5": [("n42", b) for b in ("megayak", "s7", "s11", "masaya", "s2026")],
             "the 4 public, all pairs": list(itertools.combinations(["megayak", "s7", "masaya", "s2026"], 2))}
    rbar = {}
    for name, ps in pairs.items():
        rbar[name] = float(np.mean([Rr[tags.index(a), tags.index(b)] for a, b in ps]))
        print(f"  mean residual correlation, {name}: {rbar[name]:.4f}")
    r = rbar["the 4 public, all pairs"]
    lam = {k: k * r / (1 + (k - 1) * r) for k in (1, 2, 4, 6, 8, 12, 1000)}
    print(f"  Spearman-Brown with r = {r:.4f} (as if exchangeable): reliability of the k-LM residual average "
          + "  ".join(f"k={k} {v:.3f}" for k, v in lam.items()))
    # does the part of a new LM that the 4 public ones lack still carry the target? (logistic, cross-fitted)
    return dict(r2=r2, r2_lm=r2_lm, Rr=Rr.tolist(), rbar=rbar, lam=lam)


def part_d(y, folds):
    log = os.path.join(OUT, "stack_subsets.jsonl")
    if not os.path.exists(log):
        print("\n(no stack results yet: run `stack` first)")
        return None
    recs = {(r["pool"], r["bits"]): r for r in map(json.loads, open(log))}
    print(f"\n=== D. Stack value: 0052 recipe over the pool + LM subsets ({len(recs)} configs done) ===")
    yi = y.astype(int)
    oofs = {}

    def oof(pool, b):
        if (pool, b) not in oofs:
            oofs[(pool, b)] = np.load(os.path.join(OUT, f"oof_{pool}_{b}.npy")).astype(np.float64)
        return oofs[(pool, b)]

    def contrast(pool, b1, b0):
        """fold-mean AUC difference (b1 - b0), its paired DeLong SE (folds combined), folds up, per fold."""
        d, var = [], 0.0
        for k in range(5):
            m = folds == k
            dk, sek = paired(yi[m], oof(pool, b1)[m], oof(pool, b0)[m]); d.append(dk); var += sek ** 2
        d = np.array(d)
        return d.mean(), np.sqrt(var) / 5, int((d > 0).sum()), d

    def fmt(c):
        return f"{c[0] * U:+6.2f} +/- {c[1] * U:4.2f}u ({c[2]}/5 up; per fold " + " ".join(f"{x * U:+.1f}" for x in c[3]) + ")"

    out = {}
    zero = "0" * 6
    pubb, allb = bits(PUB), "1" * 6
    for pool in ("full", "clean"):
        have = {b: r for (p, b), r in recs.items() if p == pool}
        if zero not in have:
            continue
        print(f"\n  pool '{pool}' ({'0023 minus its 4 LMs: 104 members' if pool == 'full' else 'also without the 2 wide stacks: 102'})")
        if pool == "full" and pubb in have:
            ref = np.load(os.path.join(ROOT, "artifacts/0052_strat-full-cbag/oof.npy"))
            dd = [abs(have[pubb]["fold_auc"][k] - roc_auc_score(yi[folds == k], ref[folds == k])) for k in range(5)]
            print(f"   check: pool + the 4 public LMs reproduces 0052, max |fold AUC diff| {max(dd) * U:.4f}u")
        G = {b: np.array(r["fold_auc"]) - np.array(have[zero]["fold_auc"]) for b, r in have.items()}
        for lab, b1, b0 in [("4 public LMs vs none (their total value)", pubb, zero),
                            ("all 6 LMs vs none", allb, zero),
                            ("all 6 vs the 4 public (+ s11 + n42)", allb, pubb),
                            ("4 public + n42 vs 4 public (= 0104 vs 0052)", bits(PUB + ["own_n42"]), pubb),
                            ("4 public + s11 vs 4 public", bits(PUB + ["own_s11"]), pubb)]:
            if b1 in have and b0 in have:
                c = contrast(pool, b1, b0); out[(pool, lab)] = c
                print(f"   {lab:46s} {fmt(c)}")
        if allb in have:
            print("   each LM given the other five (all 6 minus it):")
            for n in LMS:
                b0 = bits([m for m in LMS if m != n])
                if b0 in have:
                    c = contrast(pool, allb, b0)
                    print(f"     {SHORT[n]:8s} {fmt(c)}")
        if pool != "full" or len(have) < 64:
            continue
        Gk = {k: [G[b].mean() for b in G if b.count("1") == k] for k in range(7)}
        print("   G(k): mean gain over no LM across the subsets of size k (u), and M(k): mean gain of one more LM")
        Mk = {}
        for k in range(6):
            gains = [G[b2].mean() - G[b].mean() for b in G if b.count("1") == k
                     for j in range(6) if b[j] == "0" for b2 in [b[:j] + "1" + b[j + 1:]]]
            Mk[k] = (np.mean(gains), np.std(gains), sum(g > 0 for g in gains), len(gains))
        for k in range(7):
            m = f"   M({k}) = {Mk[k][0] * U:+.2f}u (sd over additions {Mk[k][1] * U:.2f}u, {Mk[k][2]}/{Mk[k][3]} > 0)" if k < 6 else ""
            print(f"    G({k}) = {np.mean(Gk[k]) * U:+6.2f}u  (range {min(Gk[k]) * U:+.1f} .. {max(Gk[k]) * U:+.1f}){m}")
        ks = np.arange(7)
        gm = np.array([np.mean(Gk[k]) for k in ks])
        (g_inf, r), _ = curve_fit(sb, ks, gm, p0=(gm[-1] * 1.2, 0.5), bounds=([0, 1e-4], [1, 1]))
        per_fold = []
        for f in range(5):
            gf = np.array([np.mean([G[b][f] for b in G if b.count("1") == k]) for k in ks])
            try:
                (gi, rf), _ = curve_fit(sb, ks, gf, p0=(max(gf[-1], 1e-6) * 1.2, 0.5), bounds=([-1, 1e-4], [1, 1]))
            except RuntimeError:
                gi, rf = np.nan, np.nan
            per_fold.append((gi, rf))
        gis = np.array([p[0] for p in per_fold])
        print(f"   fit G(k) = G_inf k r / (1 + (k-1) r) on the fold means: G_inf {g_inf * U:+.2f}u, r {r:.3f} -> "
              f"G(4) {sb(4, g_inf, r) * U:+.2f}u, G(6) {sb(6, g_inf, r) * U:+.2f}u, G(7) {sb(7, g_inf, r) * U:+.2f}u, "
              f"G(12) {sb(12, g_inf, r) * U:+.2f}u")
        print(f"   per-fold fits: G_inf " + " ".join(f"{g * U:+.1f}" for g in gis) + f"u, r " +
              " ".join(f"{p[1]:.2f}" for p in per_fold) + f"; headroom G_inf - G(6) per fold " +
              " ".join(f"{(p[0] - sb(6, *p)) * U:+.2f}" for p in per_fold) + "u")
        out[("full", "fit")] = (g_inf, r, per_fold)
        out[("full", "Gk")] = {k: float(np.mean(v)) for k, v in Gk.items()}
        out[("full", "Mk")] = Mk
    return out


def report():
    X, names, y, folds = load()
    part_a(X, names, y, folds)
    part_a2(X, names, y, folds)
    part_c(X, names, y, folds)
    part_c(X, names, y, folds, "clean")
    part_b(y, folds)
    part_d(y, folds)


if __name__ == "__main__":
    {"stack": run_stack, "report": report, "d": lambda: part_d(*[load()[i] for i in (2, 3)])}[sys.argv[1]]()
