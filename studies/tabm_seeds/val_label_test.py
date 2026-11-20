"""Can a pytabkit model, configured as one of 0109's public NN members, take anything from the labels or rows of the
validation set it is given? Same data, same seed, only the validation set changes; compare the predictions.

    work/venv-ptk/bin/python -I studies/tabm_seeds/val_label_test.py [--model tabm|realmlp-megayak|realmlp-yekenot]

  tabm             0108: yekenot's TabM_D (n_epochs=1, patience=1), as in kernels/tabm_seeds
  realmlp-megayak  0106: megayak's RealMLP_TD (n_ens 8, n_epochs 2, stop_epoch 2), data/ext/dl1120/.../run_mlp.py
  realmlp-yekenot  0107: yekenot's RealMLP_TD (n_ens 16, n_epochs 3, no stop_epoch: pytabkit keeps the best epoch on
                   the validation metric), ref/ps-s6-e11-realmlp-pytabkit; run F forces the last epoch instead

Any env with pytabkit 1.8.0 (here a CPU-torch venv). Results: work/logs/tabm_val_label_test*.log:
  tabm, realmlp-megayak: A = A' = B = C = D bit for bit; only E (an unseen category: a new init) differs.
  realmlp-yekenot: the kept epoch follows the validation labels (A, B keep epoch 1; C, D epoch 3), and a run that
  keeps the last epoch equals F (stop_epoch=3) bit for bit.
"""
import argparse, contextlib, importlib.metadata as md, io, re, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pytabkit import RealMLP_TD_Classifier, TabM_D_Classifier

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="tabm", choices=["tabm", "realmlp-megayak", "realmlp-yekenot"])
a = ap.parse_args()

TABM = dict(verbosity=0, val_metric_name="1-auc_ovr", tabm_k=8, n_epochs=1, patience=1, batch_size="auto",
            lr=0.0012, weight_decay=0.001, arch_type="tabm", num_emb_type="pwl", d_embedding=12, num_emb_n_bins=8,
            n_blocks=3, d_block=512, dropout=0.02)
REALMLP = dict(sq_mom=0.988, lr_sched="flat_anneal", wd_sched="cos_log_15", first_layer_lr_factor=0.25, embedding_size=5,
               max_one_hot_cat_size=16, hidden_sizes=[512, 256, 128], act="silu", p_drop=0.05, p_drop_sched="pow5",
               plr_hidden_1=16, plr_hidden_2=8, plr_act_name="gelu", plr_lr_factor=0.1151, plr_sigma=0.75, ls_eps=0.01,
               ls_eps_sched="sqrt_cos", add_front_scale=False, bias_init_mode="neg-uniform-dynamic-2",
               tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"])
MEGAYAK = dict(REALMLP, verbosity=0, val_metric_name="1-auc_ovr", n_ens=8, n_epochs=2, stop_epoch=2, batch_size=288,
               use_early_stopping=False, lr=0.053, wd=0.018)
YEKENOT = dict(REALMLP, verbosity=2, val_metric_name="1-auc_ovr", n_ens=16, n_epochs=3, batch_size=288,
               use_early_stopping=False, early_stopping_additive_patience=10, early_stopping_multiplicative_patience=1,
               lr=0.073, wd=0.038)


def fit(Xtr, ytr, Xv, yv, cats, extra):
    """the member's own call: TabM and megayak pass cat_col_names, yekenot lets pytabkit detect category columns"""
    if a.model == "tabm":
        m = TabM_D_Classifier(**TABM, random_state=0, device="cpu", n_threads=4)
        m.fit(Xtr, ytr, Xv, yv, cat_col_names=cats)
    elif a.model == "realmlp-megayak":
        m = RealMLP_TD_Classifier(**{**MEGAYAK, **extra}, random_state=0, device="cpu", n_threads=4)
        m.fit(Xtr, ytr, Xv, yv, cat_col_names=cats)
    else:
        m = RealMLP_TD_Classifier(**{**YEKENOT, **extra}, random_state=0, device="cpu", n_threads=4)
        m.fit(Xtr, ytr, Xv, yv)
    return m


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
print(f"model {a.model}; pytabkit {md.version('pytabkit')}, torch {md.version('torch')}; train {n_tr} "
      f"(pos {ytr.mean():.3f}), validation {n_va}, test {n_te}; every category occurs in train")

Xva_new = Xva.copy()                                 # one validation row with a category the training rows lack
Xva_new["c0"] = Xva_new["c0"].cat.add_categories(["new"])
Xva_new.iloc[0, Xva_new.columns.get_loc("c0")] = "new"
runs = {
    "A  scored fold as validation, true labels": (Xva, yva, {}),
    "A' the same again (determinism)": (Xva, yva, {}),
    "B  same rows, labels shuffled": (Xva, pd.Series(np.random.RandomState(1).permutation(yva.values), index=yva.index), {}),
    "C  same rows, labels flipped": (Xva, 1 - yva, {}),
    "D  2000 training rows as validation": (Xtr.iloc[:n_va], ytr.iloc[:n_va], {}),
    "E  scored fold with one unseen category": (Xva_new, yva, {}),
}
if a.model == "realmlp-yekenot":
    runs["F  true labels, stop_epoch=3 (last epoch, no choice)"] = (Xva, yva, {"stop_epoch": 3})
P = {}
for name, (Xv, yv, extra) in runs.items():
    t0 = time.time()
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        m = fit(Xtr, ytr, Xv, yv, cats, extra)
    P[name] = (m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1])
    ref = P[next(iter(P))]
    ep = re.findall(r"Epoch (\d+)/\d+: val 1-auc_ovr = ([0-9.]+)", out.getvalue())
    eps = (" | val 1-auc_ovr by epoch " + " ".join(v for _, v in ep)) if ep else ""
    print(f"{name:52s} max |p - p_A| scored rows {np.abs(P[name][0] - ref[0]).max():.2e}, "
          f"test {np.abs(P[name][1] - ref[1]).max():.2e} ({time.time() - t0:.0f}s){eps}", flush=True)
F = next((k for k in P if k.startswith("F ")), None)
if F:   # which runs are the last-epoch model itself?
    for name, (pv, pt) in P.items():
        print(f"  vs F: {name:50s} max |p - p_F| scored rows {np.abs(pv - P[F][0]).max():.2e}, "
              f"test {np.abs(pt - P[F][1]).max():.2e}")
