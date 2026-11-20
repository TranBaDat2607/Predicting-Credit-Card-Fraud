"""Selection-aware gain of a member scout: for each fold k, pick the config with the best mean gain on the other four
folds (every config probed on the same base, de-duplicated by name) and score it on fold k.

    python studies/public_members_scout/select_lofo.py                  # configs added to 0052 (the 11-20 scout)
    python studies/public_members_scout/select_lofo.py --base-add mega_realmlp,yek_realmlp_ptk,yek_tabm_ptk   # to 0109
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--base-add", default="", help="the base pool's added members, as given to member_probe.py")
ap.add_argument("--pool", default="full")
ap.add_argument("--outer", default="ours")
a = ap.parse_args()
want = sorted(t for t in a.base_add.split(",") if t)
rows = {}
for l in open("work/scout1120/member_probe.jsonl"):
    r = json.loads(l)
    if (r.get("pool", "full") != a.pool or sorted(r.get("base_add", [])) != want
            or r.get("outer", "ours") != a.outer):
        continue
    name = r["member"].split(" (")[0].replace("ALL new", "ALL 10 new")
    rows[name] = np.array(r["per_fold"])
names = list(rows); G = np.array([rows[n] for n in names])
print(f"{len(names)} configs on the base 0052 pool + {want or 'nothing'} ({a.pool} pool, outer {a.outer})")
pick = []
for k in range(5):
    other = [j for j in range(5) if j != k]
    j = int(np.argmax(G[:, other].mean(1)))
    pick.append(G[j, k]); print(f"fold {k}: chosen on the other folds = {names[j]} ({G[j, other].mean():+.2f}u there), on fold {k} {G[j, k]:+.1f}u")
pick = np.array(pick)
best = int(np.argmax(G.mean(1)))
print(f"selection-aware (leave-one-fold-out) {pick.mean():+.2f}u, {(pick > 0).sum()}/5 up | naive best {names[best]} {G[best].mean():+.2f}u")
