"""#36 check: does a label-free student beat its own teacher on rows neither saw, and why (studies/endgame_six).

    python studies/endgame_six/distill_check.py name=teacher.npy:preds_dir [...]

teacher.npy: the teacher margin per train row (only fold 0 is used). preds_dir: kernels/six/mlp_jobs.py reg outputs
(reg_s<seed>_p<half>.npz: the student trained on one half of fold 0, scoring the other half). For each teacher: the
student's AUC on fold 0 (each half scored by the student of the other half; seeds averaged as values) against the
teacher's AUC on the same rows, paired DeLong.

A student only sees features and the teacher's values on the other half. It can beat the teacher on fold 0 by
(a) smoothing what the teacher gets wrong as a function of x, (b) averaging out per-row noise of the teacher that is
not a function of x, or (c) a leak: a member whose model trained on rows of fold 0 (a member built on another split)
puts those rows' labels into the teacher's values on the other half, and the student carries them across.
(c) and the part of (b) that only OOF predictions have (one fold model per row instead of the test-time average)
would not carry over to test. A teacher built only from members on our split (fold-0 values from models that never
saw fold 0) has no (c).
"""
import glob, os, sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "studies/lm_generator"))
from probe_member import paired  # noqa: E402

U = 1e5
z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
y, folds = z["y"].astype(int), z["folds"]
f0 = np.flatnonzero(folds == 0)
for arg in sys.argv[1:]:
    name, spec = arg.split("=", 1)
    tpath, pdir = spec.rsplit(":", 1)
    t = np.load(tpath).astype(np.float64)
    files = sorted(glob.glob(os.path.join(pdir, "reg_s*_p*.npz")))
    seeds = sorted({int(os.path.basename(f).split("_")[1][1:]) for f in files})
    acc, cnt = np.zeros(len(y)), np.zeros(len(y))
    full = []
    for s in seeds:
        one = np.full(len(y), np.nan)
        for h in (0, 1):
            p = os.path.join(pdir, f"reg_s{s}_p{h}.npz")
            if os.path.exists(p):
                with np.load(p) as d:
                    one[d["idx"]] = d["oof"]
        if np.isfinite(one[f0]).all():
            full.append(s)
            acc[f0] += one[f0]; cnt[f0] += 1
    if not full:
        print(f"{name}: no seed covers fold 0 yet ({len(files)} files)")
        continue
    st = acc[f0] / cnt[f0]
    d, se = paired(y[f0], st, t[f0])
    print(f"{name:12s} seeds {full}: student fold-0 AUC {roc_auc_score(y[f0], st):.5f} | teacher "
          f"{roc_auc_score(y[f0], t[f0]):.5f} | student - teacher {d * U:+6.1f} +/- {se * U:4.1f}u (z {d / se:+.1f}) "
          f"| corr {np.corrcoef(st, t[f0])[0, 1]:.4f}")
