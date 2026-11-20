"""Can pytabkit's TabM (the recipe of 0108 / kernels/tabm_seeds: n_epochs=1, patience=1) take anything from the labels
or rows of the validation set it requires? Same data, same seed, only the validation set changes; compare predictions.

    work/venv-ptk/bin/python -I studies/tabm_seeds/val_label_test.py    # a venv with pytabkit 1.8.0 (CPU torch)

Result (work/logs/tabm_val_label_test.log): A = A' = B = C = D bit for bit; E differs on every row (4.7e-2).
"""
import importlib.metadata as md, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pytabkit import TabM_D_Classifier

PARAMS = dict(verbosity=0, val_metric_name="1-auc_ovr", tabm_k=8, n_epochs=1, patience=1, batch_size="auto",
              lr=0.0012, weight_decay=0.001, arch_type="tabm", num_emb_type="pwl", d_embedding=12, num_emb_n_bins=8,
              n_blocks=3, d_block=512, dropout=0.02)
rng = np.random.RandomState(0)
n_tr, n_va, n_te = 6000, 2000, 2000
n = n_tr + n_va + n_te
X = pd.DataFrame({f"x{j}": rng.randn(n) for j in range(6)})
for j in range(3):
    X[f"c{j}"] = rng.randint(0, 5, n)
logit = X.x0 - 0.7 * X.x1 + 0.5 * X.x2 * X.x3 + 0.6 * (X.c0 == 2) - 0.4 * X.c1 - 2.5
y = pd.Series((rng.rand(n) < 1 / (1 + np.exp(-logit))).astype(int))
cats = [f"c{j}" for j in range(3)]
X[cats] = X[cats].astype(str).astype("category")
tr, va, te = np.arange(n_tr), np.arange(n_tr, n_tr + n_va), np.arange(n_tr + n_va, n)
Xtr, ytr, Xva, yva, Xte = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va], X.iloc[te]
print(f"pytabkit {md.version('pytabkit')}, torch {md.version('torch')}; train {n_tr} (pos {ytr.mean():.3f}), "
      f"validation {n_va}, test {n_te}; every category occurs in train")

Xva_new = Xva.copy()                                 # one validation row with a category the training rows lack
Xva_new["c0"] = Xva_new["c0"].cat.add_categories(["new"])
Xva_new.iloc[0, Xva_new.columns.get_loc("c0")] = "new"
runs = {
    "A  scored fold as validation, true labels": (Xva, yva),
    "A' the same again (determinism)": (Xva, yva),
    "B  same rows, labels shuffled": (Xva, pd.Series(np.random.RandomState(1).permutation(yva.values), index=yva.index)),
    "C  same rows, labels flipped": (Xva, 1 - yva),
    "D  2000 training rows as validation": (Xtr.iloc[:n_va], ytr.iloc[:n_va]),
    "E  scored fold with one unseen category": (Xva_new, yva),
}
P = {}
for name, (Xv, yv) in runs.items():
    t0 = time.time()
    m = TabM_D_Classifier(**PARAMS, random_state=0, device="cpu", n_threads=4)
    m.fit(Xtr, ytr, Xv, yv, cat_col_names=cats)
    P[name] = (m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1])
    ref = P[next(iter(P))]
    print(f"{name:44s} max |p - p_A| on the scored rows {np.abs(P[name][0] - ref[0]).max():.2e}, "
          f"on test {np.abs(P[name][1] - ref[1]).max():.2e}  ({time.time() - t0:.0f}s)", flush=True)
