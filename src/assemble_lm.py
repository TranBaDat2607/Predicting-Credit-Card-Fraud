"""Assemble one seed of the target-first LM member (kernels/lm_tf, lm_member.py) into OOF + test predictions.

    python src/assemble_lm.py --seed 11 --name lm_tf_s11            # all 5 folds present -> ledger record
    python src/assemble_lm.py --seed 11 --name lm_tf_s11 --preview  # fold AUCs of what has arrived, nothing logged
    python src/assemble_lm.py --seed 42 --name lm_n42 --base distilgpt2 --natural \
        --dirs "work/lmstate/*/lm/out/n42"                         # runs of make_kernel.py tags (out/<tag>/)

Each Kaggle session writes, per fold f, lm/out/s<seed>_g<gpu>/oof_f.npy: log p(row | y) for y in {0, 1} under K_OOF
random column orders, rows = fold f's validation rows in train order (StratifiedKFold(5, shuffle, 42) on is_fraud, the
split of data/folds.csv, checked here), and test_f.npy: the same for every test row under K_TEST orders.
Log-odds = logsumexp over orders under y=1 minus under y=0 plus the training part's prior log-odds (lm_member.bayes).
The test prediction is the mean of the five fold models' log-odds.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
from kgkit.experiment import Ledger  # noqa: E402


def bayes(ll, prior):
    t = np.logaddexp.reduce(ll[:, :, 1].astype(np.float64), axis=1)
    f = np.logaddexp.reduce(ll[:, :, 0].astype(np.float64), axis=1)
    return t - f + np.log(prior / (1 - prior))


def find(seed, kind, f, dirs=None):
    pats = dirs or [f"data/ext/kout-lm-tf-*/lm/out/s{seed}_g*"]
    hits = sorted({os.path.realpath(h) for d in pats for h in glob.glob(f"{d}/{kind}_{f}.npy")})
    if len(hits) > 1:   # the same fold in two sessions (copied forward by a links handoff): must be identical
        assert all(np.array_equal(np.load(hits[0]), np.load(h)) for h in hits[1:]), hits
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--notes", default="")
    ap.add_argument("--dirs", nargs="+", default=None, help="glob(s) of out/<tag> folders holding oof_<f>/test_<f>.npy")
    ap.add_argument("--base", default="gpt2")
    ap.add_argument("--natural", action="store_true", help="the run used natural-text rows (NATURAL=1)")
    ap.add_argument("--parent", default=None)
    args = ap.parse_args()
    t0 = time.time()
    y = pd.read_csv("data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy().astype(int)
    folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
    n_test = len(pd.read_csv("data/test.csv", usecols=["id"]))
    oof = np.full(len(y), np.nan)
    tests, scores, srcs = [], [], []
    for f in range(5):
        fo, ft = find(args.seed, "oof", f, args.dirs), find(args.seed, "test", f, args.dirs)
        if fo is None or ft is None:
            print(f"fold {f}: not there yet")
            continue
        va = np.flatnonzero(folds == f)               # sorted train-order indices = lm_member's folds[f][1]
        prior = y[folds != f].mean()
        ll, lt = np.load(fo), np.load(ft)
        assert ll.shape[0] == len(va) and lt.shape[0] == n_test, (f, ll.shape, lt.shape)
        oof[va] = bayes(ll, prior)
        tests.append(bayes(lt, prior))
        scores.append(roc_auc_score(y[va], oof[va]))
        srcs.append(fo)
        print(f"fold {f}: AUC {scores[-1]:.5f}  ({ll.shape[1]} orders OOF, {lt.shape[1]} test)  {fo}")
    done = ~np.isnan(oof)
    if done.any():
        print(f"seed {args.seed}: {len(scores)} fold(s), pooled AUC {roc_auc_score(y[done], oof[done]):.5f}")
    if args.preview:
        np.save(f"work/lm_{args.name}_partial_oof.npy", oof)
        print("preview: nothing logged; partial OOF (NaN = missing folds) -> work/")
        return
    assert done.all(), "not all folds are there; use --preview"
    rec = Ledger().log(
        args.name, roc_auc_score(y, oof), fold_scores=scores, model="gpt2_target_first_lm",
        params={"seed": args.seed, "base": args.base, "natural": args.natural, "epochs": 8, "batch": 32, "lr": 5e-5, "amp": "float16",
                "orders_oof": 10, "orders_test": 4, "source": "third_party/megayak_lm/lm_member.py (CC0), patched"},
        features=["all raw columns, label first, random column order"], notes=args.notes,
        oof=oof, test_pred=np.mean(tests, 0), parent=args.parent, runtime_s=round(time.time() - t0, 1), tags=["lm", "gpu"])
    print("logged", rec["id"])


if __name__ == "__main__":
    main()
