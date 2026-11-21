"""Endgame six (s6e11, 2026-11-21): own pytabkit RealMLP runs on 2x T4 for backlog #34 (train on 90%), #23 (multi-split
bagging), #33 (soft pseudo-label student) and #36 (distillation student). Study: studies/endgame_six/README.md.

Recipe: megayak/s6e11-realmlp-member run_mlp.py (ledger 0106): pytabkit 1.8.0 RealMLP_TD_Classifier, n_ens 8,
2 epochs, the model after the last epoch (stop_epoch=2, no early stopping), the same inputs (raw columns, integer parts
and cents as categories, quantile bins, two category crosses, target encoding of the crosses and of
hours_since_last_txn fitted inside the training rows). What differs, for honesty:
- pytabkit's required validation set = N_VAL rows of the training part, rows it also trains on (megayak passed the
  scored fold; with a fixed last epoch it chose nothing, but its category encoder saw the scored rows).
- Seeds 0-7.
Jobs (--plan):
- f5: our frozen folds (StratifiedKFold(5, shuffle, 42), sha256-checked): train on 4 folds, score the 5th + test.
- h10: each frozen fold in two stratified halves (StratifiedKFold(2, shuffle, 100 + k), as src/train_gbdt.py
  --scheme 10in5): a half is scored by a model trained on every other row (90%).
- s7 / s11 / s13: StratifiedKFold(5, shuffle, seed) on the target.
- pl (plan B): fold k, training rows = 4 folds (true labels) + the test rows outside test part k with labels drawn
  from the fold-safe teacher of fold k (teacher_test_folds.npy: probabilities of models that never saw fold k);
  scores fold k + test part k (test parts: KFold(5, shuffle, 42) on the test rows).
- reg (plan B): distillation student, no labels anywhere: RealMLP_TD_Regressor on 0109's margin (z-scored), trained on
  one half of a block and scoring the other half (blocks: fold 0 halves for the proof of concept).
- plan C: the pl student on every fold, seeds 0-7 (the full run of #33, only after its fold-0 gate passes).

    python mlp_jobs.py --plan A        # on Kaggle: run.py (kernels/six/make_kernel.py) unpacks this file and runs it
    KG_DATA=data KG_OUT=work/six_smoke work/venv-ptk/bin/python -I kernels/six/mlp_jobs.py --plan A --smoke

Writes KG_OUT/preds/<tag>.npz: idx (scored train rows), oof (their predictions), test (all test rows, or test part k
for pl), tidx (test rows scored, pl only), auc, secs; KG_OUT/summary.json.
"""
import glob, hashlib, io, json, os, subprocess, sys, time, traceback
from contextlib import redirect_stdout

NF = 5
FOLD_SHA = "6133bec68225cb0860bc56c164005283417b69f88b6723e5138cd2f821af1b04"   # data/folds.csv fold column, int8
SMOKE = "--smoke" in sys.argv
PLAN = sys.argv[sys.argv.index("--plan") + 1] if "--plan" in sys.argv else "A"
OUT = os.environ.get("KG_OUT", "/kaggle/working")
N_VAL = 1024 if SMOKE else 8192
P = dict(verbosity=0, val_metric_name="1-auc_ovr", n_ens=8, n_epochs=2, stop_epoch=2, batch_size=288,
         use_early_stopping=False, lr=0.053, wd=0.018, sq_mom=0.988, lr_sched="flat_anneal", wd_sched="cos_log_15",
         first_layer_lr_factor=0.25, embedding_size=5, max_one_hot_cat_size=16, hidden_sizes=[512, 256, 128],
         act="silu", p_drop=0.05, p_drop_sched="pow5", plr_hidden_1=16, plr_hidden_2=8, plr_act_name="gelu",
         plr_lr_factor=0.1151, plr_sigma=0.75, ls_eps=0.01, ls_eps_sched="sqrt_cos", add_front_scale=False,
         bias_init_mode="neg-uniform-dynamic-2",
         tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"])
# distillation student: the same net as a regressor on the teacher margin; more epochs for a 70k-row block
P_REG = {**{k: v for k, v in P.items() if k not in ("val_metric_name", "ls_eps", "ls_eps_sched")},
         "n_epochs": 8, "stop_epoch": 8, "val_metric_name": "rmse"}


def plan_jobs():
    if PLAN == "A":
        jobs = [dict(scheme="f5", seed=s, part=k) for s in range(8) for k in range(NF)]
        jobs += [dict(scheme="h10", seed=s, part=k * 2 + h) for s in range(8) for k in range(NF) for h in range(2)]
        jobs += [dict(scheme=f"s{S}", seed=s, part=k) for S in (7, 11, 13) for s in range(4) for k in range(NF)]
    elif PLAN == "B":
        jobs = [dict(scheme="pl", seed=s, part=0) for s in range(4)]
        jobs += [dict(scheme="f5", seed=s, part=0) for s in range(4)]      # the paired control of the pl student
        jobs += [dict(scheme="reg", seed=s, part=h) for s in range(4) for h in range(2)]
    elif PLAN == "C":                           # #33 full run after the gate: pl seeds 0-7, every fold (B did fold 0, 0-3)
        jobs = [dict(scheme="pl", seed=s, part=k) for s in range(8) for k in range(NF) if not (k == 0 and s < 4)]
    else:
        raise SystemExit(f"unknown plan {PLAN}")
    if "--only" in sys.argv:                    # e.g. --only reg (a CPU-side subset of a plan)
        keep = sys.argv[sys.argv.index("--only") + 1].split(",")
        jobs = [j for j in jobs if j["scheme"] in keep]
    if "--seeds" in sys.argv:                   # e.g. --seeds 0 (a control run on one seed)
        keep_s = [int(v) for v in sys.argv[sys.argv.index("--seeds") + 1].split(",")]
        jobs = [j for j in jobs if j["seed"] in keep_s]
    if SMOKE:
        jobs = ([j for j in jobs if j["seed"] == 0 and j["scheme"] not in ("pl", "reg")][:2]
                + [j for j in jobs if j["scheme"] == "pl"][:1] + [j for j in jobs if j["scheme"] == "reg"][:1])
    return jobs


def tag(j):
    return f"{j['scheme']}_s{j['seed']}_p{j['part']}"


T0 = time.time()


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} [{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def find_input(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) + glob.glob(os.path.join(os.environ.get("KG_INPUTS", "."), name))
    if not hits:
        raise SystemExit(f"STOP: input {name} not found")
    return hits[0]


def load():
    """megayak's inputs (label-free encodings fit on train, applied to test), our folds, checked"""
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import KBinsDiscretizer

    d = os.environ.get("KG_DATA") or os.path.dirname(
        [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)
         if os.path.exists(os.path.join(os.path.dirname(p), "sample_submission.csv"))][0])
    tr, te = pd.read_csv(f"{d}/train.csv"), pd.read_csv(f"{d}/test.csv")
    y = tr["is_fraud"].astype(float).astype(int).values
    tr, te = tr.drop(columns=["id", "is_fraud"]), te.drop(columns=["id"])
    cat = [c for c in tr.columns if tr[c].dtype == bool or not pd.api.types.is_numeric_dtype(tr[c])]
    num = [c for c in tr.columns if c not in cat]
    dec = [c for c in num if (tr[c] % 1 != 0).any()]

    def coded(a, b):
        codes, uniq = pd.factorize(a)
        look = {u: i for i, u in enumerate(uniq)}
        return codes.astype("int32"), b.map(look).fillna(-1).astype("int32")

    new = []
    for c in num:
        tr[c + "_int"], te[c + "_int"] = coded(np.floor(tr[c]), np.floor(te[c])); new.append(c + "_int")
    for c in dec:
        tr[c + "_cents"], te[c + "_cents"] = coded((tr[c] * 100).round() % 100, (te[c] * 100).round() % 100)
        new.append(c + "_cents")
    for c, nb in [("merchant_risk_score", 7), ("hours_since_last_txn", 500), ("hours_since_last_txn", 1000)]:
        kb = KBinsDiscretizer(n_bins=nb, encode="ordinal", strategy="quantile", subsample=None)
        n = f"{c}_q{nb}"
        tr[n] = kb.fit_transform(tr[[c]]).ravel().astype("int32"); te[n] = kb.transform(te[[c]]).ravel().astype("int32")
        new.append(n)
    crosses = []
    for cols in [("merchant_category", "card_type", "txn_count_last_24h"), ("merchant_category", "customer_age")]:
        n = "x_" + "_".join(cols)
        j = lambda df: df[list(cols)].astype(str).agg("_".join, axis=1)
        tr[n], te[n] = coded(j(tr), j(te)); new.append(n); crosses.append(n)
    for n in new:
        tr[n] = tr[n].astype("category"); te[n] = te[n].astype("category")
    cats = cat + new
    folds = np.zeros(len(tr), np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(NF, shuffle=True, random_state=42).split(np.zeros(len(tr)), y)):
        folds[va] = k
    sha = hashlib.sha256(folds.tobytes()).hexdigest()
    if sha != FOLD_SHA:
        raise SystemExit(f"STOP: the fold split differs from data/folds.csv (sha256 {sha})")
    if SMOKE:
        keep = np.arange(0, len(tr), 25)
        tr, y, folds = tr.iloc[keep].reset_index(drop=True), y[keep], folds[keep]
        te = te.iloc[:5000].reset_index(drop=True)
    return tr, y, te, folds, cats, crosses + ["hours_since_last_txn"]


def split(j, y, folds, n_test):
    """(training rows, scored rows, test rows scored) of a job"""
    import numpy as np
    from sklearn.model_selection import KFold, StratifiedKFold

    n = len(y); s = j["scheme"]; p = j["part"]
    if s in ("f5", "pl"):
        tr, va = np.flatnonzero(folds != p), np.flatnonzero(folds == p)
    elif s == "h10":
        k, h = divmod(p, 2)
        va_k = np.flatnonzero(folds == k)
        b = list(StratifiedKFold(2, shuffle=True, random_state=100 + k).split(np.zeros(len(va_k)), y[va_k]))[h][1]
        va = np.sort(va_k[b]); tr = np.setdiff1d(np.arange(n), va)
    elif s.startswith("s") and s[1:].isdigit():
        tr, va = list(StratifiedKFold(NF, shuffle=True, random_state=int(s[1:])).split(np.zeros(n), y))[p]
    elif s == "reg":                        # fold-0 halves: train on one half, score the other
        va0 = np.flatnonzero(folds == 0)
        halves = list(StratifiedKFold(2, shuffle=True, random_state=2026).split(np.zeros(len(va0)), y[va0]))
        tr, va = np.sort(va0[halves[p][0]]), np.sort(va0[halves[p][1]])
    else:
        raise ValueError(s)
    tidx = np.arange(n_test)
    if s == "pl":
        tidx = list(KFold(NF, shuffle=True, random_state=42).split(np.zeros(n_test)))[p][1]
    if s == "reg":
        tidx = np.arange(0)                 # the proof of concept scores fold 0 only
    return tr, va, tidx


def worker(g):
    import numpy as np
    import pandas as pd
    import torch
    from pytabkit import RealMLP_TD_Classifier, RealMLP_TD_Regressor
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import TargetEncoder

    torch.set_num_threads(int(os.environ.get("KG_THREADS", "2")))
    X, y, Xt, folds, cats, te_src = load()
    te_names = [c + "_te" for c in te_src]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = margin = None
    log(f"[w{g}] {torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'} ready: train {X.shape}, test {Xt.shape}")
    for j in plan_jobs():
        t_ = tag(j)
        res, claim = f"{OUT}/preds/{t_}.npz", f"{OUT}/claims/{t_}"
        if os.path.exists(res):
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        t = time.time(); s = j["seed"]
        try:
            tr, va, tidx = split(j, y, folds, len(Xt))
            rs = np.random.RandomState(10_000 + 100 * s + j["part"] + 7 * len(j["scheme"]))
            if j["scheme"] == "reg":                                  # distillation: no label anywhere
                if margin is None:
                    margin = np.load(find_input(os.environ.get("KG_REG_TEACHER", "t0109_oof.npy"))).astype(np.float64)
                    if SMOKE:
                        margin = margin[np.arange(0, len(margin), 25)]
                    margin = (margin - margin[folds == 0].mean()) / margin[folds == 0].std()
                feats = [c for c in X.columns]                        # no target encoding (it would need labels)
                Xa, Xb = X.iloc[tr][feats].copy(), X.iloc[va][feats].copy()
                dv = rs.choice(len(tr), min(N_VAL, len(tr) // 10), replace=False)
                m = RealMLP_TD_Regressor(**P_REG, random_state=s, device=dev)
                with redirect_stdout(io.StringIO()):
                    m.fit(Xa, margin[tr], Xa.iloc[dv], margin[tr][dv], cat_col_names=cats)
                pva = m.predict(Xb).astype(np.float32).ravel()
                pte = np.zeros(0, np.float32)
                auc = float(roc_auc_score(y[va], pva))
            else:
                Xa, Xb, Xte = X.iloc[tr].copy(), X.iloc[va].copy(), Xt.iloc[tidx].copy()
                enc = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=s)   # inside the training rows
                Xa[te_names] = enc.fit_transform(Xa[te_src], y[tr])
                Xb[te_names] = enc.transform(Xb[te_src]); Xte[te_names] = enc.transform(Xte[te_src])
                dv = rs.choice(len(tr), N_VAL, replace=False)        # pytabkit's validation rows: training rows
                Xv, yv = Xa.iloc[dv], y[tr][dv]
                Xf, yf = Xa, y[tr]
                if j["scheme"] == "pl":                               # + test rows outside test part k, drawn labels
                    if teacher is None:
                        teacher = np.load(find_input("teacher_test_folds.npy")).astype(np.float64)
                    pl_idx = np.setdiff1d(np.arange(len(Xt)), tidx)
                    pt = np.clip(teacher[j["part"]][pl_idx], 0, 1)
                    lab = (np.random.RandomState(50_000 + s).rand(len(pl_idx)) < pt).astype(int)
                    Xp = Xt.iloc[pl_idx].copy(); Xp[te_names] = enc.transform(Xp[te_src])
                    Xf = pd.concat([Xa, Xp], axis=0, ignore_index=True); yf = np.r_[y[tr], lab]
                m = RealMLP_TD_Classifier(**P, random_state=s, device=dev)
                with redirect_stdout(io.StringIO()):
                    m.fit(Xf, yf, Xv, yv, cat_col_names=cats)
                pva = m.predict_proba(Xb)[:, 1].astype(np.float32)
                pte = m.predict_proba(Xte)[:, 1].astype(np.float32)
                auc = float(roc_auc_score(y[va], pva))                # reported only: nothing is chosen on it
            with open(res + ".part", "wb") as fh:
                np.savez(fh, idx=va.astype(np.int32), oof=pva, test=pte, tidx=tidx.astype(np.int32), auc=auc,
                         secs=time.time() - t, worker=g, n_train=len(tr))
            os.replace(res + ".part", res)
        except BaseException:
            os.remove(claim)
            traceback.print_exc()
            raise
        log(f"[w{g}] {t_}: AUC {auc:.5f} on {len(va)} rows (train {len(tr)}), {time.time() - t:.0f}s "
            f"({len(glob.glob(f'{OUT}/preds/*.npz'))}/{len(plan_jobs())} done)")
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()


def main():
    for d in ("preds", "claims"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    X, y, Xt, folds, cats, te_src = load()                      # fail fast: data, features, fold check
    log(f"plan {PLAN}: {len(plan_jobs())} jobs; {X.shape[1]} inputs ({len(cats)} categorical) + {len(te_src)} TE; "
        f"train {X.shape[0]}, test {Xt.shape[0]}; folds match data/folds.csv")
    del X, Xt
    try:
        gpus = [l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()
                if l.startswith("GPU")]
    except OSError:
        gpus = []
    log(f"GPUs: {gpus}")
    if not SMOKE and not gpus and os.environ.get("KG_ALLOW_CPU") != "1":   # KG_ALLOW_CPU=1: small jobs (reg) on CPU
        raise SystemExit("STOP: no GPU visible")
    nw = min(2, len(gpus)) or 1
    for attempt in range(2):                                    # a second round only re-runs jobs a crash left
        procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", str(g)] + sys.argv[1:],
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g) if gpus else "",
                                           OMP_NUM_THREADS=os.environ.get("KG_THREADS", "2"),
                                           MKL_NUM_THREADS=os.environ.get("KG_THREADS", "2")))
                 for g in range(nw)]
        codes = [p.wait() for p in procs]
        missing = [j for j in plan_jobs() if not os.path.exists(f"{OUT}/preds/{tag(j)}.npz")]
        log(f"workers exited {codes}; {len(missing)} jobs missing")
        if not missing:
            break
    try:
        import importlib.metadata as md
        versions = {p: md.version(p) for p in ("torch", "pytabkit", "scikit-learn", "pandas", "numpy")}
    except Exception as e:                                       # noqa: BLE001
        versions = str(e)
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(dict(plan=PLAN, params=P, params_reg=P_REG, n_val=N_VAL, fold_sha256=FOLD_SHA, gpus=gpus,
                       minutes=round((time.time() - T0) / 60, 1), smoke=SMOKE, versions=versions,
                       missing=[tag(j) for j in missing]), f, indent=1)
    log("done")
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker(int(sys.argv[sys.argv.index("--worker") + 1]))
    else:
        main()
