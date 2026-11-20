"""8-seed TabM on our frozen folds: one fixed epoch, and the scored fold never enters fit() (s6e11, 2026-11-20).

Recipe: yekenot/ps-s6-e11-tabm-pytabkit (ledger 0108): pytabkit 1.8.0 TabM_D, k = 8, n_epochs = 1, the same 52
features (label-free encodings fit on train and applied to test, plus a target encoding of 2 crosses fit inside the
training part) and the same parameters. What differs, for honesty and reproducibility:
- The scored fold never enters fit(). pytabkit's TabM refuses to train without a validation set, so it gets
  N_VAL rows of the training part, rows it also trains on. With one epoch, its "restore the best epoch" step has one
  epoch to choose from, so these rows decide nothing.
  pytabkit also fits its category encoder on the training and validation rows together. With the scored fold as the
  validation set (the public run), OOF rows with a category unseen in training got a code of their own and test rows
  did not; here both are unseen alike.
- Folds: StratifiedKFold(5, shuffle, 42), checked against the sha256 of our data/folds.csv fold column.
- Seeds 0-7 for the model and for the target encoder's inner shuffle (the public run used 42).
- Column types are declared, so a pandas that reads strings as "str" changes nothing.
Both T4s: one worker process per GPU; the workers claim (seed, fold) jobs from one list, seed by seed.

    python tabm_member.py        # on Kaggle: run.py (written by make_kernel.py) unpacks this file and runs it
    KG_DATA=data KG_OUT=<dir> python kernels/tabm_seeds/tabm_member.py --smoke    # local CPU check, subsample
    python tabm_member.py --gapcheck   # seed 42 (the public run's), 5 folds, validation = scored fold (the public
                                       # call) and = training rows (ours): the paired effect of that one choice

Writes to KG_OUT (default /kaggle/working): preds/s<seed>_f<fold>.npz (oof: the fold's rows in train order; test),
oof_seeds.npy (seeds x train rows), test_seeds.npy (seeds x test rows, mean of the 5 fold models), summary.json.
"""
import glob, hashlib, json, os, subprocess, sys, time, traceback

SEEDS = list(range(8))
NF = 5
FOLD_SHA = "6133bec68225cb0860bc56c164005283417b69f88b6723e5138cd2f821af1b04"   # data/folds.csv fold column, int8
SMOKE = "--smoke" in sys.argv
GAPCHECK = "--gapcheck" in sys.argv
OUT = os.environ.get("KG_OUT", "/kaggle/working")
N_VAL = 1024 if SMOKE else 8192          # the validation rows pytabkit requires, drawn from the training part
# (seed, fold, validation set): "train" = N_VAL rows of the training part, "scored" = the scored fold (the public call)
JOBS = ([(42, k, v) for k in (range(1) if SMOKE else range(NF)) for v in ("scored", "train")] if GAPCHECK else
        [(s, k, "train") for s in (SEEDS[:1] if SMOKE else SEEDS) for k in (range(2) if SMOKE else range(NF))])
PARAMS = dict(verbosity=0, val_metric_name="1-auc_ovr", tabm_k=8, n_epochs=1, patience=1, batch_size="auto",
              lr=0.0012, weight_decay=0.001, arch_type="tabm", num_emb_type="pwl", d_embedding=12, num_emb_n_bins=8,
              n_blocks=3, d_block=512, dropout=0.02)
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type", "is_foreign_transaction",
       "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
       "is_ai_generated_scam_attempt"]
CROSSES = [("merchant_category", "card_type", "txn_count_last_24h"), ("merchant_category", "customer_age")]
T0 = time.time()


def tag(s, k, v):
    return f"s{s}_f{k}" + ("_scoredval" if v == "scored" else "")


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} [{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def load():
    """yekenot's features (all label-free: fit on train, applied to test), the frozen folds, checked"""
    import numpy as np
    import pandas as pd
    import inspect
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import KBinsDiscretizer

    d = os.environ.get("KG_DATA") or os.path.dirname(
        [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)
         if os.path.exists(os.path.join(os.path.dirname(p), "sample_submission.csv"))][0])
    train, test = pd.read_csv(f"{d}/train.csv"), pd.read_csv(f"{d}/test.csv")
    assert list(train.columns) == ["id"] + NUM + CAT + ["is_fraud"], list(train.columns)
    assert list(test.columns) == ["id"] + NUM + CAT, list(test.columns)
    y = train["is_fraud"].astype(np.float64)
    X, Xt = train[NUM + CAT].copy(), test[NUM + CAT].copy()
    del train, test
    for df in (X, Xt):
        for c in CAT[:5]:
            df[c] = df[c].astype(object)
        for c in CAT[5:]:
            df[c] = df[c].astype(bool)

    def put(name, tr, te):
        X[name] = pd.Series(np.asarray(tr), index=X.index).astype("category")
        Xt[name] = pd.Series(np.asarray(te), index=Xt.index).astype("category")

    dec = []
    for c in ["amount_usd", "hours_since_last_txn", "velocity_score", "distance_from_home_km"]:
        for df in (X, Xt):
            df[f"_{c}_decimal"] = (df[c] % 1).round(2).astype("float32")
        dec.append(f"_{c}_decimal")
    for c in NUM + dec:                                         # value codes (integer part / decimal), test unseen -1
        vtr, vte = (np.floor(X[c]), np.floor(Xt[c])) if c in NUM else (X[c], Xt[c])
        codes, uniques = pd.factorize(vtr)
        put(f"{c}_cat_" if c in NUM else f"{c[1:]}_cat_", codes,
            vte.map({u: i for i, u in enumerate(uniques)}).fillna(-1).astype("int32"))
    qm = {"quantile_method": "linear"} if "quantile_method" in inspect.signature(KBinsDiscretizer).parameters else {}
    for c, nbs in {"merchant_risk_score": [7], "hours_since_last_txn": [500, 1000]}.items():
        for nb in nbs:
            kb = KBinsDiscretizer(n_bins=nb, encode="ordinal", strategy="quantile", subsample=None, **qm)
            put(f"{c}_{nb}_quantile_bin_", kb.fit_transform(X[[c]]).ravel().astype("int32"),
                kb.transform(Xt[[c]]).ravel().astype("int32"))
    crosses = []
    for cols in CROSSES:
        s = [df[cols[0]].astype(str) for df in (X, Xt)]
        for c in cols[1:]:
            s = [si + "_" + df[c].astype(str) for si, df in zip(s, (X, Xt))]
        codes, uniques = pd.factorize(s[0], sort=False)
        name = "_".join(cols) + "_"
        put(name, codes, s[1].map({u: i for i, u in enumerate(uniques)}).fillna(-1).astype("int32"))
        crosses.append(name)
    cat_names = CAT + [c for c in X.columns if c.endswith("_")]
    assert len(cat_names) == 33 and X.shape[1] == 50 and list(Xt.columns) == list(X.columns), (len(cat_names), X.shape)

    folds = np.zeros(len(X), np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(NF, shuffle=True, random_state=42).split(X, y)):
        folds[va] = k
    sha = hashlib.sha256(folds.tobytes()).hexdigest()
    if sha != FOLD_SHA:
        raise SystemExit(f"STOP: the fold split differs from data/folds.csv (sha256 {sha})")
    if SMOKE:                                                   # every 25th train row, the first 5000 test rows
        keep = np.arange(0, len(X), 25)
        X, y, folds = X.iloc[keep].reset_index(drop=True), y.iloc[keep].reset_index(drop=True), folds[keep]
        Xt = Xt.iloc[:5000].reset_index(drop=True)
    return X, y, Xt, folds, cat_names, crosses


def worker(g):
    import numpy as np
    import torch
    from pytabkit import TabM_D_Classifier
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import TargetEncoder

    torch.set_num_threads(2)
    X, y, Xt, folds, cat_names, crosses = load()
    te_names = [f"_{c}TE" for c in crosses]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"[w{g}] {torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'} ready: train {X.shape}, test {Xt.shape}")
    for s, k, v in JOBS:
        res, claim = f"{OUT}/preds/{tag(s, k, v)}.npz", f"{OUT}/claims/{tag(s, k, v)}"
        if os.path.exists(res):
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        t = time.time()
        try:
            tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            Xtr, Xva, Xte, ytr = X.iloc[tr].copy(), X.iloc[va].copy(), Xt.copy(), y.iloc[tr]
            enc = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=s)  # cross-fitted on the training part
            Xtr[te_names] = enc.fit_transform(Xtr[crosses], ytr)
            Xva[te_names] = enc.transform(Xva[crosses])
            Xte[te_names] = enc.transform(Xte[crosses])
            dv = np.random.RandomState(10_000 + 100 * s + k).choice(len(tr), N_VAL, replace=False)
            m = TabM_D_Classifier(**PARAMS, random_state=s, device=dev, n_threads=2)
            if v == "scored":                                     # --gapcheck only: the public run's call
                m.fit(Xtr, ytr, Xva, y.iloc[va], cat_col_names=cat_names)
            else:
                m.fit(Xtr, ytr, Xtr.iloc[dv], ytr.iloc[dv], cat_col_names=cat_names)
            pva = m.predict_proba(Xva)[:, 1].astype(np.float32)
            pte = m.predict_proba(Xte)[:, 1].astype(np.float32)
            auc = float(roc_auc_score(y.iloc[va], pva))           # reported only: nothing is chosen on it
            with open(res + ".part", "wb") as fh:
                np.savez(fh, oof=pva, test=pte, auc=auc, secs=time.time() - t, worker=g)
            os.replace(res + ".part", res)
        except BaseException:
            os.remove(claim)
            traceback.print_exc()
            raise
        log(f"[w{g}] seed {s} fold {k} (validation: {v}): AUC {auc:.5f}, {time.time() - t:.0f}s "
            f"({len(glob.glob(f'{OUT}/preds/*.npz'))}/{len(JOBS)} done)")
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()


def assemble(y, folds):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    groups, rows = [], []                                       # one group per (seed, validation set)
    oofs, tests = [], []
    for s, v in sorted({(s, v) for s, _, v in JOBS}):
        fk = sorted(k for s2, k, v2 in JOBS if (s2, v2) == (s, v))
        if not all(os.path.exists(f"{OUT}/preds/{tag(s, k, v)}.npz") for k in fk):
            log(f"seed {s} (validation: {v}): incomplete, left out")
            continue
        o, t = np.full(len(folds), np.nan), 0.0
        for k in fk:
            with np.load(f"{OUT}/preds/{tag(s, k, v)}.npz") as z:
                o[folds == k] = z["oof"]
                t = t + z["test"].astype(np.float64) / len(fk)
                rows.append(dict(seed=s, fold=k, val=v, auc=float(z["auc"]), secs=round(float(z["secs"]), 1),
                                 worker=int(z["worker"])))
        groups.append((s, v)); oofs.append(o); tests.append(t)
    if not groups:
        return {}
    O, T = np.vstack(oofs), np.vstack(tests)
    stem = "groups" if GAPCHECK else "seeds"
    np.save(f"{OUT}/oof_{stem}.npy", O); np.save(f"{OUT}/test_{stem}.npy", T)
    m = ~np.isnan(O[0])
    lg = np.log(np.clip(O[:, m], 1e-12, 1)) - np.log(np.clip(1 - O[:, m], 1e-12, 1))
    out = dict(seeds=[s for s, _ in groups], groups=groups,
               auc_per_seed=[round(float(roc_auc_score(y[m], o[m])), 6) for o in O],
               auc_mean_logit=round(float(roc_auc_score(y[m], lg.mean(0))), 6), jobs=rows)
    log(f"assembled {groups}: AUC each {out['auc_per_seed']}, mean of logits {out['auc_mean_logit']}")
    return out


def main():
    import numpy as np

    for d in ("preds", "claims"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    X, y, Xt, folds, cat_names, crosses = load()                # fail fast: data, features and the fold check
    log(f"{X.shape[1]} features ({len(cat_names)} categorical) + 2 target encodings; train {X.shape[0]}, "
        f"test {Xt.shape[0]}; folds match data/folds.csv")
    y = y.to_numpy()
    del X, Xt
    try:
        gpus = [l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()
                if l.startswith("GPU")]
    except OSError:
        gpus = []
    log(f"GPUs: {gpus}")
    if not SMOKE and not gpus:
        raise SystemExit("STOP: no GPU visible")
    nw = min(2, len(gpus)) or 1
    for attempt in range(2):                                    # a second round only re-runs jobs a crash left
        procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", str(g)] + sys.argv[1:],
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g) if gpus else "",
                                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"))
                 for g in range(nw)]
        codes = [p.wait() for p in procs]
        missing = [j for j in JOBS if not os.path.exists(f"{OUT}/preds/{tag(*j)}.npz")]
        log(f"workers exited {codes}; {len(missing)} jobs missing")
        if not missing:
            break
    summary = dict(assemble(y, folds), params=PARAMS, n_val_rows_from_training_part=N_VAL, fold_sha256=FOLD_SHA,
                   gpus=gpus, minutes=round((time.time() - T0) / 60, 1), smoke=SMOKE)
    try:
        import importlib.metadata as md
        summary["versions"] = {p: md.version(p) for p in ("torch", "pytabkit", "scikit-learn", "pandas", "numpy")}
    except Exception as e:                                       # noqa: BLE001
        summary["versions"] = str(e)
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    log("done")
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker(int(sys.argv[sys.argv.index("--worker") + 1]))
    else:
        main()
