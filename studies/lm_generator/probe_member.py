"""Screen target-first LM runs on the folds they have (decision rule: README.md, fixed before the results).

    python studies/lm_generator/probe_member.py s42=work/lmstate/s6e11-lm-s42-f01/lm/out/s42 \
        m42=work/lmstate/<slug>/lm/out/m42 [n42=...] [--ref s42] [--halves 10]

A run folder holds, per fold f it finished, oof_<f>.npy: [rows of fold f in train order, K orders, 2 labels] of
log p(row | y), and eval_<f>.json (the eval-subset curve over epochs). For every fold the runs have:

1. the run's AUC (log-odds = logsumexp over orders under y=1 minus under y=0) and the AUC of the mean of per-order
   log-odds;
2. paired AUC differences on the same rows, with DeLong SEs: each run vs the reference run (--ref) and vs
   megayak's public OOF (lm_megayak);
3. stack value: the 0052 recipe (equal average of the fold-z-scored margins of exact-Newton L2 logistic fits at C in
   0023's grid, on z-scored logit-rank members) over 0023's 108 members, with and without the run(s). It is
   cross-fitted across the folds the runs share (fit on the other shared fold(s), score this one); with a single
   shared fold, over --halves random halves of it. The SE is DeLong's, paired on the scored rows (stack-fit noise
   not included).
"""
import argparse, glob, json, os, re, sys

import numpy as np
from scipy.special import logit
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "studies/stack_strategies"))
from stack_strategies import CS, newton  # noqa: E402  (exact solver, 0023's C grid)

U = 1e5  # 1u = 1e-5 AUC


def delong_parts(yk, s):
    pos, neg = s[yk == 1], s[yk == 0]
    sn, sp = np.sort(neg), np.sort(pos)
    v10 = (np.searchsorted(sn, pos, "left") + np.searchsorted(sn, pos, "right")) / (2 * len(neg))
    v01 = 1 - (np.searchsorted(sp, neg, "left") + np.searchsorted(sp, neg, "right")) / (2 * len(pos))
    return v10.mean(), v10, v01


def paired(yk, a, b):
    """AUC(a) - AUC(b) on the same rows and its DeLong SE."""
    A, a10, a01 = delong_parts(yk, a)
    B, b10, b01 = delong_parts(yk, b)
    se = np.sqrt(np.var(a10 - b10, ddof=1) / len(a10) + np.var(a01 - b01, ddof=1) / len(a01))
    return A - B, se


def lse(x, axis):
    m = x.max(axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis, keepdims=True))).squeeze(axis)


def load_run(path, folds):
    out = {}
    for p in sorted(glob.glob(os.path.join(path, "oof_*.npy"))):
        f = int(re.search(r"oof_(\d+)\.npy$", p).group(1))
        ll = np.load(p).astype(np.float64)
        n = int((folds == f).sum())
        assert ll.ndim == 3 and ll.shape[0] == n and ll.shape[2] == 2, (p, ll.shape, n)
        ev = os.path.join(path, f"eval_{f}.json")
        out[f] = dict(lo=lse(ll[:, :, 1], 1) - lse(ll[:, :, 0], 1),
                      mean_lo=(ll[:, :, 1] - ll[:, :, 0]).mean(1), K=ll.shape[1],
                      curve=json.load(open(ev)) if os.path.exists(ev) else None)
    return out


def logit_rank(v):
    return logit((rankdata(v) - 0.5) / len(v))


def zs(A, ref=None):
    ref = A if ref is None else ref
    return (A - ref.mean(0)) / (ref.std(0) + 1e-12)


def cbag(Xtr, ytr, Xva):
    P = np.eye(Xtr.shape[1]); out = 0.0; w0 = b0 = None
    for C in sorted(CS):
        w0, b0, _, _ = newton(Xtr, ytr, P / C, None, w0, b0)
        s = Xva @ w0 + b0
        out = out + (s - s.mean()) / s.std()
    return out / len(CS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="tag=path to an lm/out/<tag> folder")
    ap.add_argument("--ref", default=None, help="tag of the reference run (default: the first)")
    ap.add_argument("--halves", type=int, default=10)
    ap.add_argument("--no-stack", action="store_true")
    a = ap.parse_args()
    z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
    Xo, names, y, folds = z["Xo"].astype(np.float64), list(z["names"]), z["y"].astype(int), z["folds"]
    runs = {}
    for r in a.runs:
        tag, path = r.split("=", 1)
        runs[tag] = load_run(path, folds)
        print(f"{tag}: folds {sorted(runs[tag])} from {path}")
    ref = a.ref or next(iter(runs))
    mega = Xo[:, names.index("lm_megayak")]
    pub = [n for n in names if n.startswith("lm_")]

    print("\n1-2. Single-model AUC per fold; paired differences in u (1e-5) with DeLong SE")
    for f in sorted(set().union(*[set(r) for r in runs.values()])):
        m = folds == f; yk = y[m]
        ctx = "  ".join(f"{n[3:]} {roc_auc_score(yk, Xo[m, names.index(n)]):.5f}" for n in pub)
        avg4 = np.mean([zs(Xo[m, names.index(n)][:, None])[:, 0] for n in pub], 0)
        print(f" fold {f}: public LMs {ctx}  | their mean {roc_auc_score(yk, avg4):.5f}")
        for tag, r in runs.items():
            if f not in r:
                continue
            lo = r[f]["lo"]
            d_m, se_m = paired(yk, lo, mega[m])
            txt = (f"   {tag:5s} AUC {roc_auc_score(yk, lo):.5f} (mean of per-order {roc_auc_score(yk, r[f]['mean_lo']):.5f},"
                   f" K={r[f]['K']})  vs megayak {d_m * U:+7.1f} +/- {se_m * U:4.1f}")
            if tag != ref and f in runs[ref]:
                d_r, se_r = paired(yk, lo, runs[ref][f]["lo"])
                txt += f"  vs {ref} {d_r * U:+7.1f} +/- {se_r * U:4.1f} (z {d_r / se_r:+.2f})"
            print(txt)
            if r[f]["curve"]:
                c = r[f]["curve"]
                pts = c.get("points", c) if isinstance(c, dict) else c
                print(f"         eval curve: {pts}")

    if a.no_stack:
        return
    shared = sorted(set.intersection(*[set(r) for r in runs.values()]))
    if not shared:
        print("\nno fold shared by every run: no stack probe")
        return
    print(f"\n3. Stack value (0052 recipe over 0023's 108 members) on shared folds {shared}; gains in u, DeLong SE")
    rows = np.flatnonzero(np.isin(folds, shared))
    extra = {}
    for tag, r in runs.items():                     # the run's global logit-rank over the rows it has
        v = np.full(len(y), np.nan)
        for f in shared:
            v[folds == f] = r[f]["lo"] + np.log(y[folds != f].mean() / (1 - y[folds != f].mean()))
        extra[tag] = logit_rank(v[rows])
    base = Xo[rows]
    configs = {"base": base}
    for tag in runs:
        configs[f"+{tag}"] = np.column_stack([base, extra[tag]])
    if len(runs) > 1:
        configs["+all"] = np.column_stack([base] + [extra[t] for t in runs])
    Z = {k: zs(v) for k, v in configs.items()}
    yr, fr = y[rows], folds[rows]
    scores = {k: {} for k in Z}
    if len(shared) > 1:
        for f in shared:
            va, tr = fr == f, fr != f
            for k, X in Z.items():
                scores[k][f] = [(np.flatnonzero(va), cbag(X[tr], yr[tr], X[va]))]
    else:
        f = shared[0]; rng = np.random.default_rng(0)
        for k in Z:
            scores[k][f] = []
        for rep in range(a.halves):
            h = rng.random(len(yr)) < 0.5
            for k, X in Z.items():
                s = np.zeros(len(yr))
                for part in (h, ~h):
                    sc = cbag(X[~part], yr[~part], X[part])
                    s[part] = sc
                scores[k][f].append((np.arange(len(yr)), s))
    for f in shared:
        print(f" fold {f} ({'fit on the other shared fold(s)' if len(shared) > 1 else f'{a.halves} random halves'}):")
        b_list = scores["base"][f]
        for k in Z:
            if k == "base":
                auc = np.mean([roc_auc_score(yr[i], s) for i, s in b_list])
                print(f"   base          AUC {auc:.6f}")
                continue
            ds, ses = [], []
            for (i, s), (_, sb) in zip(scores[k][f], b_list):
                d, se = paired(yr[i], s, sb); ds.append(d); ses.append(se)
            d = np.mean(ds); se = np.mean(ses)
            up = sum(x > 0 for x in ds)
            more = f" ({up}/{len(ds)} halves up)" if len(ds) > 1 else ""
            print(f"   {k:13s} gain {d * U:+6.2f} +/- {se * U:4.2f}u (z {d / se:+.2f}, P(gain>0) {norm.cdf(d / se):.2f}){more}")
        if len(runs) > 1 and f"+{ref}" in Z:
            for k in Z:
                if k in ("base", f"+{ref}") or k == "+all":
                    continue
                ds, ses = [], []
                for (i, s), (_, sr) in zip(scores[k][f], scores[f"+{ref}"][f]):
                    d, se = paired(yr[i], s, sr); ds.append(d); ses.append(se)
                print(f"   {k} vs +{ref}: {np.mean(ds) * U:+6.2f} +/- {np.mean(ses) * U:4.2f}u")


if __name__ == "__main__":
    main()
