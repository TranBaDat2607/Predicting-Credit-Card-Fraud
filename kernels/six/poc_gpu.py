"""Endgame six (s6e11, 2026-11-21): fold-0 proofs of concept on 2x T4, one per GPU. Study: studies/endgame_six/README.md.

- GPU 0, backlog #35 TabICL: context = all positives of folds 1-4 + random negatives (N_CTX rows), raw 24 columns
  (categories as codes, booleans 0/1); scores the 139,992 fold-0 rows in chunks. Nothing is chosen on fold 0.
- GPU 1, backlog #37 class-conditional neural spline flow (zuko): log p(numerics | categoricals, booleans, y) on the
  13 numeric columns (uniform dequantization at each column's resolution, then a quantile-normal map fit label-free
  on train + test). Trained on folds 1-4 (fraud rows weighted x10; a 2% slice of the training part is watched, the
  last epoch is kept); fold-0 score = log p(x | c, y=1) - log p(x | c, y=0), averaged over K dequantization draws.

    python poc_gpu.py            # on Kaggle (run.py from kernels/six/make_kernel.py)
    KG_DATA=data KG_OUT=work/six_smoke python kernels/six/poc_gpu.py --smoke --only flow

Writes KG_OUT/poc/tabicl_f0.npz and flow_f0.npz (idx = fold-0 train rows, oof), KG_OUT/poc/*.json.

Full TabICL run (only after the fold-0 gate passes): `--full` runs jobs f1..f4 (fold k scored with a context drawn the
PoC's way from the other folds, RandomState(k), so the PoC output is fold 0) and t0/t1 (the test rows in two halves,
one context from all train rows, RandomState(5), with the folds' positive count). Writes poc/tabicl_<job>_ctx<N>.npz
(idx = train rows for f*, test rows for t*).
"""
import glob, hashlib, json, os, subprocess, sys, time, traceback

FOLD_SHA = "6133bec68225cb0860bc56c164005283417b69f88b6723e5138cd2f821af1b04"
SMOKE = "--smoke" in sys.argv
OUT = os.environ.get("KG_OUT", "/kaggle/working")
N_CTX = 2000 if SMOKE else int(os.environ.get("N_CTX", "60000"))
T0 = time.time()
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
       "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt"]


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} [{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def load():
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold

    d = os.environ.get("KG_DATA") or os.path.dirname(
        [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)
         if os.path.exists(os.path.join(os.path.dirname(p), "sample_submission.csv"))][0])
    tr, te = pd.read_csv(f"{d}/train.csv"), pd.read_csv(f"{d}/test.csv")
    assert list(tr.columns) == ["id"] + NUM + CAT + BOOL + ["is_fraud"], list(tr.columns)
    y = tr["is_fraud"].astype(float).astype(int).values
    folds = np.zeros(len(tr), np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(tr)), y)):
        folds[va] = k
    if hashlib.sha256(folds.tobytes()).hexdigest() != FOLD_SHA:
        raise SystemExit("STOP: the fold split differs from data/folds.csv")
    return tr.drop(columns=["id", "is_fraud"]), te.drop(columns=["id"]), y, folds


def run_tabicl():
    import inspect
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import roc_auc_score
    import tabicl
    from tabicl import TabICLClassifier

    X, Xt, y, folds = load()
    for c in CAT:                                       # codes from train + test (label-free)
        codes, uniq = pd.factorize(pd.concat([X[c], Xt[c]]).astype(str))
        X[c], Xt[c] = codes[: len(X)], codes[len(X):]
    for c in BOOL:
        X[c], Xt[c] = X[c].astype(int), Xt[c].astype(int)
    X, Xt = X.astype(np.float32), Xt.astype(np.float32)
    sig = list(inspect.signature(TabICLClassifier.__init__).parameters)
    from importlib.metadata import version
    log(f"[tabicl] version {version('tabicl')}, params {sig}")
    job = os.environ.get("TABICL_JOB", "f0")             # f0 = the proof of concept
    k = int(job[1:])
    rng = np.random.RandomState(k if job[0] == "f" else 5)
    trn = np.flatnonzero(folds != k) if job[0] == "f" else np.arange(len(y))
    pos, neg = trn[y[trn] == 1], trn[y[trn] == 0]
    n_pos = min(len(pos), N_CTX // 6)                    # all 9,352 / 9,351 positives of 4 folds at 60k
    if job[0] == "t":                                   # test context: the positive count of fold 0's context
        n_pos = min(n_pos, int(np.ceil(0.8 * y.sum())))
    pos = rng.choice(pos, n_pos, replace=False)
    ctx = np.sort(np.r_[pos, rng.choice(neg, N_CTX - len(pos), replace=False)])
    if job[0] == "f":
        va, Xs = np.flatnonzero(folds == k), X
    else:
        va, Xs = np.array_split(np.arange(len(Xt)), 2)[k], Xt
    if SMOKE:
        va = va[:3000]
    kw = dict(n_estimators=2 if SMOKE else 8, device="cuda" if torch.cuda.is_available() else "cpu", random_state=0,
              kv_cache=os.environ.get("TABICL_CACHE", "repr"))          # tabicl 2.x: cache the context once
    t = time.time()
    try:
        clf = TabICLClassifier(**{k: v for k, v in kw.items() if k in sig})
        clf.fit(X.iloc[ctx], y[ctx])
    except Exception as e:                                       # noqa: BLE001  (older tabicl / cache too big)
        log(f"[tabicl] fit with {kw} failed ({e!r}); retrying without the cache")
        kw["kv_cache"] = False
        clf = TabICLClassifier(**{k: v for k, v in kw.items() if k in sig})
        clf.fit(X.iloc[ctx], y[ctx])
    log(f"[tabicl] fit on {len(ctx)} context rows ({len(pos)} positives) in {time.time() - t:.0f}s")
    chunk = int(os.environ.get("TABICL_CHUNK", "10000"))
    out = np.zeros(len(va), np.float32)
    for i in range(0, len(va), chunk):
        t = time.time()
        out[i:i + chunk] = clf.predict_proba(Xs.iloc[va[i:i + chunk]])[:, 1]
        log(f"[tabicl] rows {i}-{min(i + chunk, len(va))}: {time.time() - t:.0f}s"
            + (f" | max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if torch.cuda.is_available() else ""))
    auc = float(roc_auc_score(y[va], out)) if job[0] == "f" else float("nan")
    np.savez(f"{OUT}/poc/tabicl_{job}_ctx{N_CTX}.npz", idx=va.astype(np.int32), oof=out, auc=auc, n_ctx=len(ctx))
    json.dump(dict(job=job, auc=auc, n_ctx=len(ctx), n_pos=len(pos), kw={a: str(b) for a, b in kw.items()},
                   minutes=(time.time() - T0) / 60), open(f"{OUT}/poc/tabicl_{job}_ctx{N_CTX}.json", "w"), indent=1)
    log(f"[tabicl] {job}: " + (f"fold-{k} AUC {auc:.5f}" if job[0] == "f" else f"{len(va)} test rows scored"))


def run_flow():
    import numpy as np
    import pandas as pd
    import torch
    import zuko
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import QuantileTransformer

    X, Xt, y, folds = load()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    # resolution of each numeric column (checked on train.csv: integers; 2 decimals; velocity and risk 1 decimal)
    step = {c: 1.0 for c in NUM}
    step.update({c: 0.01 for c in ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]})
    step.update({c: 0.1 for c in ["velocity_score", "merchant_risk_score"]})
    log(f"[flow] steps {step}")
    A, At = X[NUM].to_numpy(np.float64), Xt[NUM].to_numpy(np.float64)
    S = np.array([step[c] for c in NUM])
    qt = QuantileTransformer(n_quantiles=2000, output_distribution="normal", subsample=2_000_000, random_state=0)
    qt.fit(np.r_[A, At] + (rng.random((len(A) + len(At), len(NUM))) - 0.5) * S)
    oh = pd.get_dummies(pd.concat([X[CAT], Xt[CAT]]).astype(str)).to_numpy(np.float32)[: len(X)]
    Cm = np.hstack([oh, X[BOOL].astype(np.float32).to_numpy()])
    log(f"[flow] context dims {Cm.shape[1]} + y")

    def deq(rows, g):
        z = qt.transform(A[rows] + (g.random((len(rows), len(NUM))) - 0.5) * S)
        return np.clip(z, -6, 6).astype(np.float32)

    trn, va = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)
    if SMOKE:
        trn, va = trn[::40], va[:3000]
    # v1 (pushed first): fraud x10, NSF 6 x (256, 256), wd 1e-5, last epoch. v2 (set after v1's training curve showed
    # the fraud conditional overfitting from epoch 4 on the watch slice, before any fold-0 result): fraud x1,
    # NSF 4 x (128, 128), wd 1e-4, 5% watch slice, the epoch with the best class-balanced watch NLL is kept.
    V = os.environ.get("FLOW_V", "1")
    cfg = dict(w=10.0, hid=256, T=6, wd=1e-5, watch=50, select="last") if V == "1" else \
        dict(w=1.0, hid=128, T=4, wd=1e-4, watch=20, select="watch")
    log(f"[flow] v{V}: {cfg}")
    watch = rng.choice(trn, max(1000, len(trn) // cfg["watch"]), replace=False)
    fit = np.setdiff1d(trn, watch)
    flow = zuko.flows.NSF(features=len(NUM), context=Cm.shape[1] + 1, transforms=cfg["T"],
                          hidden_features=(cfg["hid"], cfg["hid"]), bins=8).to(dev)
    epochs = 2 if SMOKE else int(os.environ.get("FLOW_EPOCHS", "30"))
    bs = 4096
    steps = epochs * (len(fit) // bs + 1)
    opt = torch.optim.AdamW(flow.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
    Ct = torch.tensor(Cm, device=dev); yt = torch.tensor(y, dtype=torch.float32, device=dev)
    w_all = np.where(y == 1, cfg["w"], 1.0).astype(np.float32)
    best, best_state = np.inf, None

    def nll(rows, g, yv=None):
        xb = torch.tensor(deq(rows, g), device=dev)
        yy = yt[rows] if yv is None else torch.full((len(rows),), float(yv), device=dev)
        cb = torch.cat([Ct[rows], yy[:, None]], 1)
        return -flow(cb).log_prob(xb)

    g = np.random.default_rng(1)
    # fp32 on purpose: spline-flow log-determinants and densities lose precision under fp16 autocast, and this
    # 13-feature flow is small (the T4 is not the bottleneck at batch 4096)
    for ep in range(epochs):
        flow.train(); t = time.time(); perm = rng.permutation(fit); tot = 0.0
        for i in range(0, len(perm), bs):
            r = perm[i:i + bs]
            w = torch.tensor(w_all[r], device=dev)
            loss = (nll(r, g) * w).sum() / w.sum()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0); opt.step(); sch.step()
            tot += loss.item() * len(r)
        flow.eval()
        with torch.no_grad():
            wl = torch.cat([nll(watch[i:i + 8192], np.random.default_rng(2)) for i in range(0, len(watch), 8192)]).cpu().numpy()
        bal = 0.5 * (wl[y[watch] == 0].mean() + wl[y[watch] == 1].mean())
        if cfg["select"] == "watch" and bal < best:
            best, best_ep = bal, ep
            best_state = {k: v.detach().clone() for k, v in flow.state_dict().items()}
        log(f"[flow] epoch {ep}: train wNLL {tot / len(perm):.4f} | watch NLL legit {wl[y[watch] == 0].mean():.4f} "
            f"fraud {wl[y[watch] == 1].mean():.4f} | balanced {bal:.4f} | {time.time() - t:.0f}s")
    if best_state is not None:
        flow.load_state_dict(best_state)
        log(f"[flow] kept epoch {best_ep} (best class-balanced watch NLL {best:.4f})")
    flow.eval()
    K = 2 if SMOKE else 8
    llr = np.zeros(len(va))
    with torch.no_grad():
        for kdraw in range(K):
            for i in range(0, len(va), 8192):
                r = va[i:i + 8192]
                l1 = -nll(r, np.random.default_rng(100 + kdraw * 1000 + i), 1).cpu().numpy()
                l0 = -nll(r, np.random.default_rng(100 + kdraw * 1000 + i), 0).cpu().numpy()
                llr[i:i + 8192] += (l1 - l0) / K
    auc = float(roc_auc_score(y[va], llr))
    sfx = "" if V == "1" else f"_v{V}"
    np.savez(f"{OUT}/poc/flow_f0{sfx}.npz", idx=va.astype(np.int32), oof=llr.astype(np.float32), auc=auc)
    json.dump(dict(auc=auc, epochs=epochs, K=K, steps=step, cfg=cfg, minutes=(time.time() - T0) / 60),
              open(f"{OUT}/poc/flow{sfx}.json", "w"), indent=1)
    log(f"[flow] fold-0 LLR AUC {auc:.5f}")


def main():
    os.makedirs(f"{OUT}/poc", exist_ok=True)
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    if "--task" in sys.argv:
        task = sys.argv[sys.argv.index("--task") + 1]
        try:
            run_tabicl() if task == "tabicl" else run_flow()
        except BaseException:
            traceback.print_exc()
            raise
        return
    try:
        gpus = [l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()
                if l.startswith("GPU")]
    except OSError:
        gpus = []
    log(f"GPUs: {gpus}")
    # one queue per GPU, so neither idles: GPU 0 TabICL at a 60k context; GPU 1 the flow, then TabICL at 150k
    queues = [[("tabicl", "60000")], [("flow", ""), ("tabicl", "150000")]]
    if "--full" in sys.argv:                 # 2 x (2 folds of 140k rows + 150k test rows), about 55 min per GPU
        queues = [[("tabicl", f"{N_CTX}:f1"), ("tabicl", f"{N_CTX}:f2"), ("tabicl", f"{N_CTX}:t0")],
                  [("tabicl", f"{N_CTX}:f3"), ("tabicl", f"{N_CTX}:f4"), ("tabicl", f"{N_CTX}:t1")]]
    if only:
        queues = [[(t, c) for t, c in q if t == only] for q in queues]
    procs = []
    for g, q in enumerate(queues):
        if not q:
            continue
        cmd = " && ".join(f"N_CTX={(c or str(N_CTX)).split(':')[0]} TABICL_JOB={(c + ':f0').split(':')[1]} "
                          f"{sys.executable} {os.path.abspath(__file__)} --task {t} "
                          + " ".join(a for a in sys.argv[1:] if a != "--full") for t, c in q)
        procs.append(subprocess.Popen(["bash", "-c", cmd.replace(" && ", " ; ")],
                                      env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % max(1, len(gpus))) if gpus else "")))
    codes = [p.wait() for p in procs]
    tasks = queues
    log(f"tasks {tasks} exited {codes}")
    if any(codes):
        sys.exit(1)


if __name__ == "__main__":
    main()
