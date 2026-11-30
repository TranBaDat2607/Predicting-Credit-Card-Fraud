"""Probe candidate public members against 0052: fold signature, closest pool member, stack gain with the exact 0052
recipe (C-bag of exact-Newton L2 logistic fits at 0023's five C, logit-rank z members, outer 5-fold; warm-started
from the 0052 fit with the new column at weight 0).

    python studies/public_members_scout/member_probe.py name=path.npy name=path.csv:column ... [--group all]

A member must have one value per train row in train order. Fold signature (dariushafshar): F = variance of the per-fold
means of its logit-rank over the variance expected by chance; a member built on our split (SKF(5, True, 42)) has
F >> 5 on our folds and F ~ 1 on another split (SKF seed 7).
"""
import json, os, sys, time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = "/home/nammovuivui/playground-series-s6e11"
for p in ("studies/stack_strategies", "studies/lm_generator", "studies/lm_coverage"):
    sys.path.insert(0, os.path.join(ROOT, p))
from stack_strategies import CS  # noqa: E402
from probe_member import logit_rank, paired  # noqa: E402
from lm_coverage import cbag_ws  # noqa: E402

U = 1e5


def load_member(spec):
    if "#" in spec:                                   # path.npy#j: column j of a 2-D array
        path, j = spec.split("#")
        return np.asarray(np.load(path, mmap_mode="r")[:, int(j)], dtype=np.float64)
    path, _, key = spec.partition(":") if not spec.endswith(".npy") else (spec, "", "")
    if path.endswith(".npy"):
        v = np.load(path, allow_pickle=False)
    elif path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            v = z[key]
    else:
        df = pd.read_csv(path)
        v = df[key].to_numpy() if key else df.iloc[:, -1].to_numpy()
    return np.asarray(v, dtype=np.float64).ravel()


def fold_F(z, f):
    m = np.array([z[f == k].mean() for k in range(5)])
    return float(m.var(ddof=1) / (z.var() / (len(z) / 5)))


def main():
    args = [a for a in sys.argv[1:] if "=" in a and not a.startswith("set:")]
    sets = {}                                           # set:NAME=tag1,tag2,... (a tag may be a prefix ending in *)
    for a in sys.argv[1:]:
        if a.startswith("set:"):
            nm, tags = a[4:].split("=", 1)
            sets[nm] = tags.split(",")
    group = "--group" in sys.argv
    z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
    names = [str(n) for n in z["names"]]
    X0 = z["Xo"].astype(np.float64)
    X0 = (X0 - X0.mean(0)) / X0.std(0)
    y, folds = z["y"].astype(np.float64), z["folds"]
    yi = y.astype(int)
    drop = sys.argv[sys.argv.index("--drop") + 1].split(",") if "--drop" in sys.argv else []
    if drop:                                            # e.g. the clean pool: --drop ser_wide_lm_stack,ser_wide_stack
        keep = [i for i, n in enumerate(names) if n not in drop]
        assert len(keep) == len(names) - len(drop), f"unknown --drop name in {drop}"
        X0, names = X0[:, keep], [names[i] for i in keep]
        print(f"dropped {drop}: pool {len(names)} members (the base is no longer 0052)", flush=True)
    wnames = sys.argv[sys.argv.index("--weights") + 1].split(",") if "--weights" in sys.argv else []
    widx = [names.index(n) for n in wnames]

    def wtxt(sols_list, extra=()):
        """fold-mean coefficient per C (ascending) of the named pool members and of the added columns"""
        items = list(zip(wnames, widx)) + [(t, X0.shape[1] + i) for i, t in enumerate(extra)]
        return "; ".join(f"{n} " + " ".join(f"{np.mean([s[C][0][j] for s in sols_list]):+.3f}" for C in sorted(CS))
                         for n, j in items)
    # --outer-seed N: the stack's outer CV on SKF(5, True, N) (--outer-seed7 = --outer-seed 7)
    oseed = int(sys.argv[sys.argv.index("--outer-seed") + 1]) if "--outer-seed" in sys.argv else (7 if "--outer-seed7" in sys.argv else None)
    f7 = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=oseed or 7).split(np.zeros(len(y)), yi)):
        f7[va] = k
    cands = {}
    for a in args:
        tag, spec = a.split("=", 1)
        v = load_member(spec)
        if v.shape != (len(y),) or not np.isfinite(v).all():
            print(f"{tag}: SKIP shape {v.shape}, finite {np.isfinite(v).all() if v.size else None}")
            continue
        zc = logit_rank(v); zc = (zc - zc.mean()) / zc.std()
        cor = X0.T @ zc / len(zc)
        j = int(np.argmax(cor))
        fa = [roc_auc_score(yi[folds == k], v[folds == k]) for k in range(5)]
        print(f"{tag:28s} AUC {np.mean(fa):.5f} | fold F ours {fold_F(zc, folds):8.1f}, split-7 {fold_F(zc, f7):5.2f} | "
              f"closest pool member {names[j]} rho {cor[j]:.4f}", flush=True)
        cands[tag] = zc
    # --base-add tag1,tag2 --ref <ledger id>: those candidates join the base pool (e.g. 0109 = 0052 + 3 NN members)
    base_add = sys.argv[sys.argv.index("--base-add") + 1].split(",") if "--base-add" in sys.argv else []
    ref_id = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else "0052_strat-full-cbag"
    if base_add:
        X0 = np.column_stack([X0] + [cands.pop(t) for t in base_add])
        names = names + base_add
        print(f"base pool + {base_add}: {X0.shape[1]} members (check against {ref_id})", flush=True)
    if not cands:
        return
    if oseed is not None:     # re-check: the stack's own outer CV on SKF(5, True, oseed); members keep their OOF
        folds = f7
        print(f"outer (stack) CV on SKF(5, shuffle, seed {oseed}); the 0052 match check below does not apply", flush=True)
    fidx = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
    t0 = time.time()
    base_oof, base_sols = np.zeros(len(y)), []
    for tr, va in fidx:
        s, sols, _ = cbag_ws(X0[tr], y[tr], X0[va], None)
        base_oof[va] = s; base_sols.append(sols)
    ref = np.load(os.path.join(ROOT, "artifacts", ref_id, "oof.npy"))
    dd = max(abs(roc_auc_score(yi[folds == k], base_oof[folds == k]) - roc_auc_score(yi[folds == k], ref[folds == k]))
             for k in range(5))
    print(f"base refit in {time.time() - t0:.0f}s, max |fold AUC diff| vs {ref_id} {dd * U:.4f}u", flush=True)
    if wnames:
        print(f"    base weights by C {sorted(CS)}: " + wtxt(base_sols), flush=True)
    if "--grad" in sys.argv:
        # unique part r of each candidate (OLS residual of its z on the base pool, label-free) and the gradient of
        # the base stack's log-likelihood along r at weight 0 (p0: its OOF through a 1-D logistic calibration):
        # z = sum(r u) / sqrt(sum(r^2 p0 (1 - p0))), u = y - p0. A diagnostic of what the stack can use, not a test.
        from sklearn.linear_model import LogisticRegression
        p0 = LogisticRegression(C=1e6, max_iter=1000).fit(base_oof[:, None], yi).predict_proba(base_oof[:, None])[:, 1]
        u, w = y - p0, p0 * (1 - p0)
        A = np.column_stack([np.ones(len(y)), X0])
        G = A.T @ A
        R = {}
        for t, zc in cands.items():
            r = zc - A @ np.linalg.solve(G, A.T @ zc)
            R[t] = r
            print(f"  {t:28s} unique share vs the base pool {r.var():.4f} | gradient z {(r @ u) / np.sqrt((r * r) @ w):+6.2f}",
                  flush=True)
        del A
        if len(R) > 1:
            ks = list(R)
            C_ = np.corrcoef(np.vstack([R[k] for k in ks]))
            print("  correlation of the unique parts:\n" + "\n".join(
                f"    {a:28s} " + " ".join(f"{C_[i, j]:+.2f}" for j in range(len(ks))) for i, a in enumerate(ks)), flush=True)
    # singles: every candidate, unless --singles tag1,tag2 names the only ones to run alone
    only = sys.argv[sys.argv.index("--singles") + 1].split(",") if "--singles" in sys.argv else list(cands)
    configs = {t: [t] for t in cands if t in only}
    for nm, tags in sets.items():
        sel = [c for c in cands if any((c.startswith(t[:-1]) if t.endswith("*") else c == t) for t in tags)]
        configs[f"{nm} ({len(sel)})"] = sel
    if group and len(cands) > 1:
        configs[f"ALL {len(cands)} new"] = list(cands)
    out = {}
    for lab, tags in configs.items():
        t0 = time.time()
        X = np.column_stack([X0] + [cands[t] for t in tags])
        oof, cfg_sols = np.zeros(len(y)), []
        for k, (tr, va) in enumerate(fidx):
            init = {C: (np.r_[w, np.zeros(len(tags))], b) for C, (w, b) in base_sols[k].items()}
            s, sols, _ = cbag_ws(X[tr], y[tr], X[va], init)
            oof[va] = s; cfg_sols.append(sols)
        del X
        d, var = [], 0.0
        for k in range(5):
            m = folds == k
            dk, sek = paired(yi[m], oof[m], base_oof[m]); d.append(dk); var += sek ** 2
        d = np.array(d); se = np.sqrt(var) / 5
        out[lab] = dict(gain_u=d.mean() * U, se_u=se * U, up=int((d > 0).sum()), per_fold=(d * U).round(2).tolist())
        print(f"  + {lab:26s} stack gain {d.mean() * U:+6.2f} +/- {se * U:4.2f}u ({(d > 0).sum()}/5 up; per fold "
              + " ".join(f"{x * U:+.1f}" for x in d) + f")  {time.time() - t0:.0f}s", flush=True)
        if wnames:
            print(f"      weights by C: " + wtxt(cfg_sols, tags), flush=True)
        out[lab]["pool"] = "clean" if drop else "full"
        out[lab]["base_add"] = sorted(base_add)            # [] = the 0052 pool; select_lofo.py --base-add filters on it
        out[lab]["outer"] = f"seed{oseed}" if oseed is not None else "ours"
    os.makedirs(os.path.join(ROOT, "work/scout1120"), exist_ok=True)
    with open(os.path.join(ROOT, "work/scout1120/member_probe.jsonl"), "a") as f:
        for lab, r in out.items():
            f.write(json.dumps(dict(member=lab, **r)) + "\n")


if __name__ == "__main__":
    main()
