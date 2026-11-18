"""Raw-scale view of the exact 0023 members: probabilities -> logit (clip 1e-7), scores/LLRs kept as they are. Test
values are quantile-mapped onto the member's OOF distribution (test rank -> OOF empirical quantile), so a refit or
fold-mean test file lands on the scale the stacker was fitted on while keeping its own ordering."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "src"); os.environ.setdefault("KGKIT_HOME", "")
from stack import PUBLIC, SETS, load_pred
from scipy.stats import rankdata
from pathlib import Path
members = [("own_0004_lgbm-leaves4-valuete", Path("artifacts/0004_lgbm-leaves4-valuete/oof.npy"),
            Path("artifacts/0004_lgbm-leaves4-valuete/test.npy"))]
for s in SETS["all"] + ["q17"]:
    members += PUBLIC[s]
members = [m for m in members if m[0] != "q17_sameer_glm10f"]
z = np.load("work/dm/stack0023_cache.npz"); assert [m[0] for m in members] == list(z["names"])
Ro, Rt, kinds = [], [], []
for n, fo, ft in members:
    o, t = load_pred(fo).astype(np.float64), load_pred(ft).astype(np.float64)
    if o.min() >= 0 and o.max() <= 1:
        o = np.log(np.clip(o, 1e-7, 1 - 1e-7) / (1 - np.clip(o, 1e-7, 1 - 1e-7))); kinds.append("prob")
    else:
        kinds.append("score")
    srt = np.sort(o)
    q = (rankdata(t) - 0.5) / len(t)
    t_map = np.interp(q * (len(srt) - 1), np.arange(len(srt)), srt)
    Ro.append(o.astype(np.float32)); Rt.append(t_map.astype(np.float32))
Ro, Rt = np.column_stack(Ro), np.column_stack(Rt)
np.savez("work/dm/stack0023_raw.npz", Ro=Ro, Rt=Rt, kinds=np.array(kinds))
from collections import Counter
print(Counter(kinds), Ro.shape, Rt.shape)
sk = ((Ro - Ro.mean(0)) / Ro.std(0))
print("standardized raw OOF: max |z| per column, top 5:", np.sort(np.abs(sk).max(0))[-5:].round(1))
