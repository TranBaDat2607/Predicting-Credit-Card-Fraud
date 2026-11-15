"""PyTorch MLP member with input-masking augmentation, on the frozen folds.

    python src/train_mlp.py --name mlp_te --mask none                 # control
    python src/train_mlp.py --name mlp_te_maskrecon --mask recon      # masked cells get the reconstruction x-hat
    python src/train_mlp.py --name x --mask recon --smoke             # 1 fold, 2 epochs, nothing logged

Inputs per row: 13 numeric columns (quantile -> normal, fitted on the fold's training rows), the 24 value-level
target encodings of train_gbdt.py (nested, inside each outer fold: logit, standardised), one-hot categoricals,
booleans, and 13 mask-indicator columns (always 0 outside training, and always 0 for --mask none).

Input masking (training batches only, a fresh draw every time a row is seen): each numeric cell is hidden with
probability --mask-p. A hidden cell's raw input becomes
  zero  : 0 (the column's centre after the normal-quantile transform)
  swap  : the same column's value of another random row in the batch
  recon : x-hat, what the other columns predict for it (src/mask_recon.py: label-free, cross-fit over train+test,
          so a row's own value never predicts itself)
and, for every variant, the target encodings of that column are set to 0 (their standardised centre: the TE is a
function of the hidden value, so leaving it would leak the cell back in) and its indicator to 1.
Fixed epochs, no early stopping or epoch selection on the scored fold.
Runs on the local CPU in fp32 (~18 s per epoch on 12 cores): no fp16/bf16 autocast, which pays off on GPUs only.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
from kgkit.experiment import Ledger  # noqa: E402
from mask_recon import BOOL, CAT, NUM, load_or_build  # noqa: E402
from train_gbdt import te_keys, value_te_fold  # noqa: E402


def build_fold(train, test, y, keys, tr, recon_tr, recon_te, seed):
    """Dense float32 inputs for all train rows and test rows, fitted on the fold's training rows only."""
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=0)
    raw_tr, raw_te = train[NUM].to_numpy(float), test[NUM].to_numpy(float)
    qt.fit(raw_tr[tr])
    A_tr, A_te = qt.transform(raw_tr), qt.transform(raw_te)
    H_tr, H_te = qt.transform(recon_tr), qt.transform(recon_te)           # x-hat on the same scale
    te_tr, te_te = value_te_fold(keys, y, tr, len(train), seed)
    L_tr = logit(np.clip(te_tr.to_numpy(float), 1e-5, 1 - 1e-5))
    L_te = logit(np.clip(te_te.to_numpy(float), 1e-5, 1 - 1e-5))
    mu, sd = L_tr[tr].mean(0), L_tr[tr].std(0) + 1e-6
    L_tr, L_te = (L_tr - mu) / sd, (L_te - mu) / sd
    oh_tr = pd.get_dummies(train[CAT].astype(str)).astype(np.float32)
    oh_te = pd.get_dummies(test[CAT].astype(str)).reindex(columns=oh_tr.columns, fill_value=0).astype(np.float32)
    B_tr, B_te = train[BOOL].to_numpy(np.float32), test[BOOL].to_numpy(np.float32)
    flags_tr, flags_te = np.zeros((len(train), len(NUM)), np.float32), np.zeros((len(test), len(NUM)), np.float32)
    X_tr = np.hstack([A_tr, L_tr, oh_tr.to_numpy(), B_tr, flags_tr]).astype(np.float32)
    X_te = np.hstack([A_te, L_te, oh_te.to_numpy(), B_te, flags_te]).astype(np.float32)
    # te_groups[j] = the TE column positions that are functions of numeric column NUM[j]
    off = len(NUM)
    te_names = list(te_tr.columns)
    G = np.zeros((len(NUM), X_tr.shape[1]), np.float32)
    for i, nm in enumerate(te_names):
        col = nm.split("_", 2)[2]
        G[NUM.index(col), off + i] = 1.0
    flag0 = X_tr.shape[1] - len(NUM)
    return X_tr, X_te, H_tr.astype(np.float32), G, flag0


class MLP(torch.nn.Module):
    def __init__(self, d, h=256, depth=3, p=0.1):
        super().__init__()
        layers, w = [], d
        for _ in range(depth):
            layers += [torch.nn.Linear(w, h), torch.nn.SiLU(), torch.nn.Dropout(p)]
            w = h
        layers.append(torch.nn.Linear(w, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def mask_batch(xb, hb, G, flag0, mode, p, gen):
    if mode == "none" or p <= 0:
        return xb
    k = len(NUM)
    M = torch.rand(xb.shape[0], k, generator=gen) < p
    xb = xb.clone()
    raw = xb[:, :k]
    if mode == "zero":
        fill = torch.zeros_like(raw)
    elif mode == "swap":
        fill = raw[torch.randperm(xb.shape[0], generator=gen)]
    else:  # recon
        fill = hb
    xb[:, :k] = torch.where(M, fill, raw)
    te_hidden = (M.float() @ G) > 0                     # TE columns of hidden cells
    xb[te_hidden] = 0.0
    xb[:, flag0:flag0 + k] = M.float()
    return xb


def predict(model, X, bs=65536):
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs])).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--mask", choices=["none", "zero", "swap", "recon"], default="none")
    ap.add_argument("--mask-p", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--parent", default=None)
    ap.add_argument("--notes", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(12)
    t0 = time.time()

    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    y = train["is_fraud"].to_numpy().astype(int)
    folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
    r_tr, r_te = load_or_build(train.drop(columns="is_fraud"), test)
    sd_full = pd.concat([train[NUM], test[NUM]]).to_numpy(float).std(0)
    # x-hat in raw units from the stored standardised residual: x - r * sd (sd over train+test, as in mask_recon)
    recon_tr = train[NUM].to_numpy(float) - r_tr[[f"{c}__res" for c in NUM]].to_numpy(float) * sd_full
    recon_te = test[NUM].to_numpy(float) - r_te[[f"{c}__res" for c in NUM]].to_numpy(float) * sd_full
    keys = te_keys(train, test, {"exact", "digit"})
    epochs = 2 if args.smoke else args.epochs

    oof, test_pred = np.zeros(len(train)), np.zeros(len(test))
    fold_scores, train_scores = [], []
    for f in range(1 if args.smoke else 5):
        tr, va = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        X_all, X_te, H_all, G, flag0 = build_fold(train, test, y, keys, tr, recon_tr, recon_te, args.seed + 1000 * f)
        torch.manual_seed(args.seed + f)
        gen = torch.Generator().manual_seed(args.seed + 100 + f)
        model = MLP(X_all.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        steps = epochs * int(np.ceil(len(tr) / args.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.2)
        Xt, Ht, yt = torch.from_numpy(X_all[tr]), torch.from_numpy(H_all[tr]), torch.from_numpy(y[tr].astype(np.float32))
        Gt = torch.from_numpy(G)
        lossf = torch.nn.BCEWithLogitsLoss()
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(tr), generator=gen)
            tot = 0.0
            for i in range(0, len(tr), args.batch):
                b = perm[i:i + args.batch]
                xb = mask_batch(Xt[b], Ht[b], Gt, flag0, args.mask, args.mask_p, gen)
                loss = lossf(model(xb), yt[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(b)
            p_va = predict(model, X_all[va])
            print(f"  fold {f} epoch {ep + 1}/{epochs}: loss {tot / len(tr):.5f} val AUC {roc_auc_score(y[va], p_va):.5f}"
                  f" | {time.time() - t0:.0f}s", flush=True)
        oof[va] = p_va
        test_pred += predict(model, X_te) / (1 if args.smoke else 5)
        fold_scores.append(roc_auc_score(y[va], p_va))
        sub = tr[np.random.default_rng(0).choice(len(tr), 100_000, replace=False)]
        train_scores.append(roc_auc_score(y[sub], predict(model, X_all[sub])))
        print(f"fold {f}: AUC {fold_scores[-1]:.5f} (train sample {train_scores[-1]:.5f})", flush=True)
    if args.smoke:
        print("smoke OK (not logged)")
        return
    cv = roc_auc_score(y, oof)
    print(f"[{args.name}] CV {cv:.5f} +/- {np.std(fold_scores):.5f} | folds " + " ".join(f"{s:.5f}" for s in fold_scores)
          + f" | train {np.mean(train_scores):.5f}")
    rec = Ledger().log(
        args.name, cv, fold_scores=fold_scores, model="mlp_torch",
        params={"mask": args.mask, "mask_p": args.mask_p, "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                "hidden": [256, 256, 256], "dropout": 0.1, "seed": args.seed, "te": "exact,digit"},
        features=NUM + [k[0] for k in keys] + CAT + BOOL + [f"mask_flag_{c}" for c in NUM],
        notes=args.notes, oof=oof, test_pred=test_pred, parent=args.parent, runtime_s=round(time.time() - t0, 1),
        tags=["mlp"], train_scores=train_scores, train_cv=float(np.mean(train_scores)))
    print("logged", rec["id"])


if __name__ == "__main__":
    main()
