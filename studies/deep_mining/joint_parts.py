"""User question 2026-11-18: does stacking ALL the 'partly informative' parts together help? Nested refits of the 0023
recipe with (A) every deep-mining screen column, (B) every own near-miss member, (C) both; fixed C=0.03 and inner-C.
Then a fake-private check: paired AUC difference on random 240k-row subsets of the nested OOF (P(private gain > 0))."""
import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
y, folds = y_folds(); n = len(y)
m = np.load("work/dm/memo_all24.npy")[:n].astype(float)
orig = np.load("work/dm/orig_members.npz")["oof"]
screens = np.column_stack([m[:, 0], m[:, 1], m[:, 0] - m[:, 1], np.load("work/dm/forensic_feats.npy")[:n],
                           np.load("work/dm/knn_oof.npy"), *[logit_rank(orig[:, j]) for j in range(orig.shape[1])],
                           logit_rank(np.load("work/dm/chowliu_oof.npy"))])
own_ids = ["0008_lgbm-glmboost-valuete", "0012_mlp-te", "0016_lm-tf-s11", "0018_aoarm-d384-e24",
           "0026_lgbm-glmboost-valuete-bpe", "0030_rtd-d256-p180-ft4", "0032_rtd-d256-p180-ft2"]
own = np.column_stack([logit_rank(np.load(f"artifacts/{e}/oof.npy").astype(float)) for e in own_ids])
print(f"screen columns {screens.shape[1]}, own near-miss members {own.shape[1]}", flush=True)
def inner_c_stack(extra):
    c = cache(); X = np.hstack([c["Xo"], std(extra)]); oof = np.zeros(n); cs = []
    for k in range(5):
        tr = folds != k; best, bs = None, -1
        for C in [0.003, 0.01, 0.03, 0.1]:
            p = np.zeros(n)
            for j in set(range(5)) - {k}:
                f = tr & (folds != j); p[folds == j] = fit_lr(X[f], y[f], C).decision_function(X[folds == j])
            s = roc_auc_score(y[tr], p[tr])
            if s > bs: best, bs = C, s
        cs.append(best); oof[folds == k] = fit_lr(X[tr], y[tr], best).decision_function(X[folds == k])
    return oof, cs
res = {}
for tag, F in [("A screens (18 cols)", screens), ("B own near-miss members (7)", own), ("C screens + own (25)", np.hstack([screens, own]))]:
    p = nested_stack(F); compare(p, label=f"{tag} C=0.03"); res[tag + " C=0.03"] = p
    p2, cs = inner_c_stack(F); compare(p2, label=f"{tag} inner C {cs}"); res[tag + " innerC"] = p2
np.savez("work/dm/joint_parts_oof.npz", **{k.replace(" ", "_"): v for k, v in res.items()})
# fake private: random 240k-row subsets, paired AUC difference vs 0023
s0 = oof0023(); rng = np.random.default_rng(0)
print("\nfake-private (240k-row subsets of the nested OOF, 400 draws): paired gain vs 0023")
for k, p in res.items():
    d = []
    for _ in range(400):
        i = rng.choice(n, 240000, replace=False)
        d.append(roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], s0[i]))
    d = np.array(d)
    print(f"  {k:40s} mean {d.mean()*1e5:+6.2f}u  sd {d.std()*1e5:5.2f}u  P(gain>0) {np.mean(d>0):.2f}", flush=True)
