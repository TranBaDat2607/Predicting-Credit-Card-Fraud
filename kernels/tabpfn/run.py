"""TabPFN-3.5 near-full-context member for playground-series-s6e11 (recon #21 / S6E9 2nd place).

ROUND 1 = fold-0 screen. Context = a subsample of folds 1-4 (all positives + random negatives up to
CONTEXT_MAX), one TabPFN-3.5 fit, predict the 139,992 fold-0 rows, save OOF + AUC. We decide whether
the near-full-context idea adds anything to stack 0023 on fold 0 before spending hours on 5 folds.

Input dataset: tabpfn_inputs.npz (built by src/make_tabpfn_inputs.py), attached as a Kaggle dataset.
Writes /kaggle/working/oof_fold0.npy, meta.json. Internet ON (pip install tabpfn, download checkpoint).
"""
# >>> kaggle-grandmaster hardware monitor: [kgmon] lines for /kaggle-monitor (`# kgmon: off` opts out) >>>
"""Live resource readings for a Kaggle notebook or script that kgkit did not build.

Paste this as the first cell (or the top of the script). Every KG_MONITOR_S seconds (default 30) it prints one
`[kgmon] {...}` line to the session log: CPU, RAM, disk and each GPU of the session, what the code says it is
doing, and when its clock started (t0, Unix seconds: the pane counts the time to the session limit from it). The kaggle-monitor pane in Claude Code follows a running kernel's log (`kaggle kernels logs -f`) and
draws the latest line; Kaggle's API reports no session resources of its own. Kernels pushed with
`kgkit gpu push` print these lines already, and when Claude Code runs `kaggle kernels push` the plugin's hook adds
this block to the kernel's .py or .ipynb itself. A code file that mentions kgmon anywhere is left alone, so a
`# kgmon: off` comment keeps it out.

Say what the code is doing, and the pane shows it beside the readings:

    kgmon_doing("fold 2: epoch 3/10")

Standard library only. Prints ASCII only. Only batch runs (Save Version / `kaggle kernels push`) have a log the
API can stream; an interactive editor session has none.
"""

# Private names, so code that later rebinds `time`, `json` or `os` (from time import time) does not break it.
import json as _kgmon_json
import os as _kgmon_os
import shutil as _kgmon_shutil
import subprocess as _kgmon_subprocess
import sys as _kgmon_sys
import threading as _kgmon_threading
import time as _kgmon_time

KGMON_T0 = _kgmon_time.time()
_KGMON_DOING = []
_KGMON_STOP = _kgmon_threading.Event()


def kgmon_doing(text=None):
    """What the code is doing now, shown in the pane; None clears it."""
    _KGMON_DOING[:] = [] if text is None else [str(text).encode("ascii", "replace").decode("ascii")[:120]]


def _kgmon_read(path):
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def _kgmon_cpu_us():
    stat = _kgmon_read("/sys/fs/cgroup/cpu.stat")
    if stat:
        for line in stat.splitlines():
            if line.startswith("usage_usec "):
                return int(line.split()[1])
    v1 = _kgmon_read("/sys/fs/cgroup/cpuacct/cpuacct.usage") or _kgmon_read("/sys/fs/cgroup/cpu,cpuacct/cpuacct.usage")
    return int(v1) // 1000 if v1 and v1.isdigit() else None


def _kgmon_cores():
    quota = (_kgmon_read("/sys/fs/cgroup/cpu.max") or "").split()
    if len(quota) == 2 and quota[0].isdigit() and int(quota[1] or 0) > 0:
        return max(1.0, int(quota[0]) / int(quota[1]))
    try:
        return float(len(_kgmon_os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return float(_kgmon_os.cpu_count() or 1)


def _kgmon_ram_mb():
    used = _kgmon_read("/sys/fs/cgroup/memory.current") or _kgmon_read("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    limit = _kgmon_read("/sys/fs/cgroup/memory.max") or _kgmon_read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    mem = {}
    for line in (_kgmon_read("/proc/meminfo") or "").splitlines():
        k, _, v = line.partition(":")
        if v.split():
            mem[k] = int(v.split()[0]) * 1024
    host = mem.get("MemTotal")
    if used and used.isdigit() and limit and limit.isdigit() and (host is None or int(limit) < host):
        return [int(used) // 2 ** 20, int(limit) // 2 ** 20]
    if host and "MemAvailable" in mem:
        return [(host - mem["MemAvailable"]) // 2 ** 20, host // 2 ** 20]
    return None


def _kgmon_disk_mb(path):
    try:
        du = _kgmon_shutil.disk_usage(path)
        return [du.used // 2 ** 20, du.total // 2 ** 20]
    except OSError:
        return None


def _kgmon_gpus():
    try:
        out = _kgmon_subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,name",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, _kgmon_subprocess.SubprocessError):
        return None
    rows = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5 and p[0].isdigit():
            try:
                rows.append([int(p[0]), int(float(p[1])), int(float(p[2])), int(float(p[3])),
                             p[4].encode("ascii", "replace").decode("ascii")])
            except ValueError:
                continue
    return rows


def _kgmon_snapshot(prev):
    now, cpu_us = _kgmon_time.time(), _kgmon_cpu_us()
    snap = {"v": 1, "t": int(now - KGMON_T0), "t0": int(KGMON_T0), "cores": round(_kgmon_cores(), 1)}
    if cpu_us is not None and prev and prev[1] is not None and now > prev[0]:
        snap["cpu"] = round(100.0 * (cpu_us - prev[1]) / 1e6 / (now - prev[0]) / snap["cores"], 1)
    ram = _kgmon_ram_mb()
    if ram:
        snap["ram"] = ram
    disk = _kgmon_disk_mb(_kgmon_os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
    if disk:
        snap["disk"] = disk
    tmp = _kgmon_disk_mb("/tmp")
    if tmp:
        snap["tmp"] = tmp
    gpus = _kgmon_gpus()
    if gpus is not None:
        snap["gpus"] = gpus
    if _KGMON_DOING:
        snap["doing"] = list(_KGMON_DOING)
    return snap, (now, cpu_us)


def _kgmon_print(snap):
    _kgmon_sys.stdout.write("[kgmon] " + _kgmon_json.dumps(snap, separators=(",", ":")) + "\n")
    _kgmon_sys.stdout.flush()


def start_kgmon(interval=None):
    """Prints a reading now, then every `interval` seconds from a background thread; 0 turns it off."""
    interval = float(_kgmon_os.environ.get("KG_MONITOR_S", "30") if interval is None else interval)
    if interval <= 0:
        return None
    snap, prev = _kgmon_snapshot(None)
    _kgmon_print(snap)

    def loop(prev=prev):
        while not _KGMON_STOP.wait(interval):
            try:
                snap, prev = _kgmon_snapshot(prev)
                _kgmon_print(snap)
            except Exception:  # a reading must never stop the code it reports on
                pass

    t = _kgmon_threading.Thread(target=loop, name="kgmon", daemon=True)
    t.start()
    return t


if __name__ == "__main__":  # not again in worker processes that re-import the script (spawn)
    start_kgmon()
# <<< kaggle-grandmaster hardware monitor <<<

import json, os, sys, time, glob, subprocess
import numpy as np

# ---- config (override via env for later rounds) -------------------------------------------------
FOLD = int(os.environ.get("TABPFN_FOLD", "0"))
CONTEXT_MAX = int(os.environ.get("TABPFN_CONTEXT", "200000"))   # round 1 safe size; raise for near-full
KVCACHE = os.environ.get("TABPFN_KVCACHE", "")                  # e.g. "int8" to shrink KV cache for big context
SEED = int(os.environ.get("TABPFN_SEED", "0"))
N_EST = int(os.environ.get("TABPFN_NEST", "2"))
BATCH = int(os.environ.get("TABPFN_BATCH", "32768"))
# graduated fallbacks on OOM: step down gently from CONTEXT_MAX so we learn the T4 ceiling
CONTEXT_FALLBACKS = [c for c in (CONTEXT_MAX, 428000, 320000, 200000, 120000) if c <= CONTEXT_MAX] or [CONTEXT_MAX]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def pip_install():
    log("installing tabpfn==9.0.0 ...")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==9.0.0"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        log("tabpfn==9.0.0 failed, trying latest tabpfn\n", r.stderr[-1500:])
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn"], check=True)


def setup_license():
    """TabPFN-3.5 weights are license-gated. Non-interactive auth needs TABPFN_TOKEN (+ TABPFN_NO_BROWSER=1)
    after the license is accepted once at https://ux.priorlabs.ai. Prefer a Kaggle Secret so the token never
    lands in the kernel source or logs; fall back to an env var. The token itself is never printed."""
    tok = os.environ.get("TABPFN_TOKEN")
    src = "env" if tok else None
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret("TABPFN_TOKEN")
            src = "kaggle-secret"
        except Exception as e:
            log("no Kaggle secret TABPFN_TOKEN:", type(e).__name__)
    if tok:
        os.environ["TABPFN_TOKEN"] = tok
        os.environ["TABPFN_NO_BROWSER"] = "1"
        log(f"TABPFN_TOKEN found via {src} (len {len(tok)}); non-interactive auth enabled")
    else:
        log("WARNING: no TABPFN_TOKEN found; the gated TabPFN-3.5 download will fail")


def find_npz():
    for p in glob.glob("/kaggle/input/**/tabpfn_inputs.npz", recursive=True):
        return p
    raise FileNotFoundError("tabpfn_inputs.npz not found under /kaggle/input")


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def build_classifier(tabpfn, cat_idx, context_rows, device):
    """Pass only kwargs the installed TabPFNClassifier accepts; S6E9 settings where available."""
    import inspect
    from tabpfn import TabPFNClassifier
    sig = inspect.signature(TabPFNClassifier.__init__)
    params = set(sig.parameters)
    log("TabPFNClassifier params:", sorted(params))
    kw = {}
    if "n_estimators" in params:
        kw["n_estimators"] = N_EST
    if "ignore_pretraining_limits" in params:
        kw["ignore_pretraining_limits"] = True
    if "fit_mode" in params:
        kw["fit_mode"] = "fit_with_cache"
    if "memory_saving_mode" in params:
        kw["memory_saving_mode"] = True       # let tabpfn auto-batch to fit GPU memory
    if KVCACHE and "kv_cache_precision" in params:
        kw["kv_cache_precision"] = KVCACHE    # e.g. int8 -> fits a larger context on a 16GB T4
    if "device" in params:
        kw["device"] = device
    if "random_state" in params:
        kw["random_state"] = SEED
    if "categorical_features_indices" in params:
        kw["categorical_features_indices"] = list(cat_idx)
    elif "categorical_features" in params:
        kw["categorical_features"] = list(cat_idx)
    if "inference_config" in params:
        # try to force a memory-light KV cache precision if the API exposes it
        try:
            from tabpfn.config import ModelInterfaceConfig  # name varies across versions
            kw["inference_config"] = ModelInterfaceConfig()
        except Exception as e:
            log("inference_config available but config import failed:", repr(e))
    log("classifier kwargs:", {k: v for k, v in kw.items() if k != "categorical_features_indices"})
    return TabPFNClassifier(**kw)


def main():
    t0 = time.time()
    setup_license()
    pip_install()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log("device", device, "| torch", torch.__version__,
        "| gpu", torch.cuda.get_device_name(0) if device == "cuda" else "-")
    import tabpfn
    log("tabpfn", getattr(tabpfn, "__version__", "?"))

    d = np.load(find_npz(), allow_pickle=True)
    Xtr, y, fold = d["Xtr"], d["y"].astype(int), d["fold"].astype(int)
    cat_idx = d["cat_idx"]
    log("Xtr", Xtr.shape, "cat cols", len(cat_idx), "| fold", FOLD)

    val_mask = fold == FOLD
    ctx_mask = ~val_mask
    Xval, yval = Xtr[val_mask], y[val_mask]
    Xc_all, yc_all = Xtr[ctx_mask], y[ctx_mask]
    log("full context", Xc_all.shape[0], "positives", int(yc_all.sum()), "| val", Xval.shape[0])

    rng = np.random.default_rng(SEED)
    pos = np.where(yc_all == 1)[0]
    neg = np.where(yc_all == 0)[0]

    oof = None
    for cmax in CONTEXT_FALLBACKS:
        if cmax >= Xc_all.shape[0]:
            sel = np.arange(Xc_all.shape[0])
        else:
            n_neg = max(0, cmax - len(pos))
            sel = np.concatenate([pos, rng.choice(neg, size=min(n_neg, len(neg)), replace=False)])
            rng.shuffle(sel)
        Xc, yc = Xc_all[sel], yc_all[sel]
        log(f"try context {len(sel)} rows (pos {int(yc.sum())}) ...")
        try:
            clf = build_classifier(tabpfn, cat_idx, len(sel), device)
            tf = time.time()
            clf.fit(Xc, yc)
            log(f"fit done in {time.time()-tf:.0f}s; predicting {len(Xval)} rows in batches of {BATCH}")
            preds = np.empty(len(Xval), dtype=np.float64)
            for i in range(0, len(Xval), BATCH):
                preds[i:i+BATCH] = clf.predict_proba(Xval[i:i+BATCH])[:, 1]
                log(f"  predicted {min(i+BATCH, len(Xval))}/{len(Xval)}")
            oof = preds
            used_context = len(sel)
            break
        except Exception as e:
            log(f"context {len(sel)} FAILED: {type(e).__name__}: {str(e)[:300]}")
            import torch as _t
            _t.cuda.empty_cache() if device == "cuda" else None
            continue

    if oof is None:
        raise RuntimeError("all context sizes failed")

    a = auc(yval, oof)
    log(f"FOLD {FOLD} AUC {a:.5f}  (context {used_context}, {time.time()-t0:.0f}s total)")
    np.save("/kaggle/working/oof_fold0.npy", oof)
    json.dump({"fold": FOLD, "auc": a, "context": int(used_context), "n_est": N_EST,
               "seed": SEED, "val_ids": d["id_tr"][val_mask].tolist()[:5],
               "n_val": int(len(oof)), "secs": round(time.time()-t0)},
              open("/kaggle/working/meta.json", "w"))
    log("wrote oof_fold0.npy, meta.json")


if __name__ == "__main__":
    main()
