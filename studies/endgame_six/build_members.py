"""Assemble the endgame-six members from per-job predictions and log them (studies/endgame_six/README.md).

    python studies/endgame_six/build_members.py mlp --kout data/ext/kout-s6e11-six-mlp-a [--log]
    python studies/endgame_six/build_members.py gbdt-msplit --ids 0117_gbdt-ies-f5,<split7>,<split11>,<split13> [--log]

mlp: from kernels/six/mlp_jobs.py plan A preds/<scheme>_s<seed>_p<part>.npz:
- mlp_f5      our folds, seeds 0-7: mean logit over seeds (OOF), test = mean logit over seeds of the fold-model mean
- mlp_h10     #34, the 10-in-5 split, seeds 0-7; test = mean over the 10 models and the seeds
- mlp_msplit  #23, splits 42 (= f5 seeds 0-3), 7, 11, 13 (seeds 0-3 each): per split the mean logit over its seeds,
              then the mean over the 4 splits (OOF and test alike)
gbdt-msplit: #23 for our GBDT, the mean logit of the given records' OOF (one record per split) and of their tests.
A member's score on our folds is the AUC of its OOF on each frozen fold (each row's value comes only from models that
did not train on it).
"""
import argparse, glob, os, re, sys

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))


def lg(p):
    return logit(np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7))


def load_scheme(kout, scheme, seeds, n, n_test):
    """per seed: OOF logit (n,) and test logit (n_test,) = mean over the scheme's parts"""
    out = {}
    for s in seeds:
        files = sorted(glob.glob(f"{kout}/preds/{scheme}_s{s}_p*.npz"))
        if not files:
            continue
        o = np.full(n, np.nan); t = np.zeros(n_test); parts = 0
        for f in files:
            with np.load(f) as z:
                o[z["idx"]] = lg(z["oof"]); t += lg(z["test"]); parts += 1
        want = 10 if scheme == "h10" else 5
        if parts != want or np.isnan(o).any():
            print(f"  {scheme} seed {s}: {parts}/{want} parts, {np.isnan(o).sum()} rows missing: left out")
            continue
        out[s] = (o, t / parts)
    return out


def report(name, oof, y, folds):
    fs = [roc_auc_score(y[folds == k], oof[folds == k]) for k in range(5)]
    print(f"{name:12s} mean fold AUC {np.mean(fs):.5f} | folds " + " ".join(f"{f:.5f}" for f in fs))
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["mlp", "gbdt-msplit"])
    ap.add_argument("--kout", default="data/ext/kout-s6e11-six-mlp-a")
    ap.add_argument("--ids", default="")
    ap.add_argument("--log", action="store_true")
    a = ap.parse_args()
    z = np.load(os.path.join(ROOT, "work/dm/stack0023_cache.npz"))
    y, folds = z["y"].astype(int), z["folds"]
    n, n_test = len(y), z["Xt"].shape[0]
    members = {}
    if a.what == "mlp":
        f5 = load_scheme(a.kout, "f5", range(8), n, n_test)
        h10 = load_scheme(a.kout, "h10", range(8), n, n_test)
        sp = {S: load_scheme(a.kout, f"s{S}", range(4), n, n_test) for S in (7, 11, 13)}
        for s, (o, _) in sorted(f5.items()):
            report(f"  f5 seed {s}", o, y, folds)
        if f5:
            members["mlp_f5"] = (np.mean([o for o, _ in f5.values()], 0), np.mean([t for _, t in f5.values()], 0),
                                 dict(scheme="f5", seeds=sorted(f5)))
        if h10:
            members["mlp_h10"] = (np.mean([o for o, _ in h10.values()], 0), np.mean([t for _, t in h10.values()], 0),
                                  dict(scheme="10in5", seeds=sorted(h10)))
        splits = {42: {s: v for s, v in f5.items() if s < 4}, **sp}
        if all(len(v) for v in splits.values()):
            so = [np.mean([o for o, _ in v.values()], 0) for v in splits.values()]
            st = [np.mean([t for _, t in v.values()], 0) for v in splits.values()]
            members["mlp_msplit"] = (np.mean(so, 0), np.mean(st, 0),
                                     dict(scheme="multi-split", splits={str(S): sorted(v) for S, v in splits.items()}))
        notes = {"mlp_f5": "endgame six control: own pytabkit RealMLP (megayak recipe, fixed 2 epochs, validation rows "
                           "from the training part) on our folds, mean logit of seeds 0-7",
                 "mlp_h10": "endgame six #34: mlp_f5 recipe on the 10-in-5 split (each half of a frozen fold scored by "
                            "a model trained on the other 90% of rows), seeds 0-7",
                 "mlp_msplit": "endgame six #23: mlp_f5 recipe on 4 splits (our folds seeds 0-3 + SKF seeds 7/11/13 "
                               "seeds 0-3), mean logit per split, then over the splits"}
        parent = "0106_pub-megayak-realmlp8"
    else:
        ids = [i for i in a.ids.split(",") if i]
        oo = [lg(np.load(os.path.join(ROOT, "artifacts", i, "oof.npy"))) for i in ids]
        tt = [lg(np.load(os.path.join(ROOT, "artifacts", i, "test.npy"))) for i in ids]
        for i, o in zip(ids, oo):
            report(f"  {i[:10]}", o, y, folds)
        members["gbdt_msplit"] = (np.mean(oo, 0), np.mean(tt, 0), dict(scheme="multi-split", records=ids))
        notes = {"gbdt_msplit": "endgame six #23: own GBDT (0026 recipe, honest inner-slice stop) on 4 splits "
                                "(frozen folds + SKF seeds 7/11/13), mean logit of the 4 OOFs (each per-row OOF) "
                                "and of the 4 tests: " + ",".join(ids)}
        parent = "0117_gbdt-ies-f5"
    for name, (o, t, params) in members.items():
        fs = report(name, o, y, folds)
        os.makedirs(os.path.join(ROOT, "work/six_members"), exist_ok=True)
        np.save(os.path.join(ROOT, f"work/six_members/{name}_oof.npy"), expit(o).astype(np.float32))
        np.save(os.path.join(ROOT, f"work/six_members/{name}_test.npy"), expit(t).astype(np.float32))
        if a.log:
            from kgkit.experiment import Ledger
            rec = Ledger().log(name, float(roc_auc_score(y, o)), fold_scores=fs, model="pytabkit RealMLP_TD"
                               if name.startswith("mlp") else "lgbm", params=params, notes=notes[name],
                               oof=expit(o), test_pred=expit(t), parent=parent, tags=["endgame-six", "member"])
            print("logged", rec["id"])


if __name__ == "__main__":
    main()
