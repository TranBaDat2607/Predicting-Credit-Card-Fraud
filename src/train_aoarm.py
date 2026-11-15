"""AO-ARM: an any-order autoregressive transformer trained from scratch as a generative classifier, P(x | y).

    python src/train_aoarm.py --name aoarm_s1 --folds 0            # one fold (what `kgkit gpu build` runs per GPU)
    python src/train_aoarm.py --name aoarm_s1 --assemble           # all folds present -> OOF/test + ledger record
    python src/train_aoarm.py --name t --folds 0 --smoke           # tiny CPU check, nothing logged

The idea comes from Kaggle S6E10 solution write-ups (1st: target-first GPT-2; 4th: any-order transformer from scratch
with pretraining on all rows; 7th: bagged generative transformer seeds), rebuilt here for this data.

Row encoding: every numeric column with decimals is written as fixed-width digits of its value on the cent / tenth
grid (most significant first; digit-prefix signal is real here, studies/eda_deep); integer, categorical and boolean
columns are one token each. A row is [label] + its columns in a fresh random order, digits of one column kept
together. The input at step t is the previous token + its slot (column, digit) + the slot predicted next, so the
model always knows what it is asked for; logits are restricted to the tokens valid for that slot.

Training (per seed): (1) label-free pretraining on ALL train + test rows with an 'unknown' label token (no labels,
so it is the same for every fold and cached per seed); (2) fine-tuning on the fold's training rows with their labels.
Scoring: log p(row | y) for y in {0, 1} under K random orders; log-odds = logsumexp_K(y=1) - logsumexp_K(y=0) plus
the training part's prior log-odds (same as lm_member.bayes).
Outputs (gpu build contract): artifacts/<name>/fold<k>_oof.npy, fold<k>_idx.npy, fold<k>_test.npy.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

DEC = {"amount_usd": 2, "hours_since_last_txn": 2, "distance_from_home_km": 2, "account_balance_usd": 2,
       "velocity_score": 1, "merchant_risk_score": 1}
TOK = ["txn_count_last_24h", "card_age_months", "customer_age", "cvv_retry_count", "time_of_day_hour", "day_of_week",
       "prior_disputes", "merchant_category", "card_type", "auth_method", "channel", "device_type",
       "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
       "is_ai_generated_scam_attempt"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- encoding
def encode(full: pd.DataFrame):
    """tokens [n, S] (int64), slot_col [S], slot_pos [S], allowed [S, V] (bool), n_cols."""
    cols, toks, slot_col, slot_pos = [], [], [], []
    vocab_next = 10                                   # 0..9 = digits, shared by all digit slots
    allowed_sets = []
    for ci, c in enumerate(list(DEC) + TOK):
        cols.append(c)
        if c in DEC:
            v = np.round(full[c].to_numpy(float) * 10 ** DEC[c]).astype(np.int64)
            assert v.min() >= 0, c
            w = len(str(int(v.max())))
            for p in range(w):
                toks.append((v // 10 ** (w - 1 - p)) % 10)
                slot_col.append(ci)
                slot_pos.append(p)
                allowed_sets.append(np.arange(10))
        else:
            codes, uniq = pd.factorize(full[c].astype(str), sort=True)
            toks.append(codes.astype(np.int64) + vocab_next)
            slot_col.append(ci)
            slot_pos.append(0)
            allowed_sets.append(np.arange(vocab_next, vocab_next + len(uniq)))
            vocab_next += len(uniq)
    V = vocab_next
    allowed = np.zeros((len(allowed_sets), V), bool)
    for s, a in enumerate(allowed_sets):
        allowed[s, a] = True
    return (np.stack(toks, 1), np.array(slot_col), np.array(slot_pos), allowed, len(cols))


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, nh, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p))
        self.nh, self.p = nh, p

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.nh, d // self.nh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.ln2(x))


class AOARM(nn.Module):
    def __init__(self, V, S, d=256, nl=6, nh=8, p=0.1):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.slot = nn.Embedding(S, d)
        self.nxt = nn.Embedding(S, d)
        self.lab = nn.Embedding(3, d)                 # 0 legit, 1 fraud, 2 unknown (label-free pretraining)
        self.pos = nn.Embedding(S, d)
        self.blocks = nn.ModuleList([Block(d, nh, p) for _ in range(nl)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.drop = nn.Dropout(p)

    def forward(self, xs, ss, lab):
        """xs, ss: [b, S] tokens and slots in sequence order; returns logits [b, S, V] for xs[:, t] at step t."""
        b, S = xs.shape
        h = self.nxt(ss) + self.pos.weight[None, :S]
        prev = self.tok(xs[:, :-1]) + self.slot(ss[:, :-1])
        h = h + torch.cat([self.lab(lab)[:, None], prev], 1)
        h = self.drop(h)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln(h))


def orders(b, slot_col, slot_pos, n_cols, gen):
    """[b, S] slot ids: columns in a random order per row, digits of one column together, MSB first."""
    rank = torch.argsort(torch.rand(b, n_cols, generator=gen, device=slot_col.device), 1).argsort(1)
    key = rank[:, slot_col] * 64 + slot_pos[None]
    return torch.argsort(key, 1)


def seq_logprob(model, tok_b, lab_b, slot_col, slot_pos, allowed, n_cols, gen):
    """Sum over the row of log p(token | previous tokens, label) under one random order per row: [b]."""
    ss = orders(len(tok_b), slot_col, slot_pos, n_cols, gen)
    xs = tok_b.gather(1, ss)
    logits = model(xs, ss, lab_b).float()
    logits = logits.masked_fill(~allowed[ss], float("-inf"))
    lp = logits.log_softmax(-1).gather(2, xs[..., None]).squeeze(-1)
    return lp.sum(1)


def train(model, tokens, labels, rows, epochs, batch, lr, enc, seed, tag, deadline=None, reserve=0.0, curve=None):
    slot_col, slot_pos, allowed, n_cols = enc
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    steps = epochs * math.ceil(len(rows) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.03,
                                                anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    S = tokens.shape[1]
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed + ep))
        tot, n = 0.0, 0
        for i in range(0, len(rows), batch):
            r = rows[perm[i:i + batch]]
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lp = seq_logprob(model, tokens[r], labels[r], slot_col, slot_pos, allowed, n_cols, gen)
            loss = -lp.mean() / S
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(r)
            n += len(r)
        el = time.time() - t0
        log(f"{tag}: epoch {ep + 1}/{epochs} loss/token {tot / n:.4f} | {el / 60:.1f} min")
        if curve and (ep + 1) % curve[0] == 0:          # learning curve for the log only: never selects an epoch
            ev_rows, ev_y, prior = curve[1], curve[2], curve[3]
            from sklearn.metrics import roc_auc_score
            z = bayes(score(model, tokens, ev_rows, 2, enc, 999), prior)
            log(f"{tag}: epoch {ep + 1} curve AUC (2 orders, fixed val subsample) {roc_auc_score(ev_y, z):.5f}")
        if deadline and time.time() + el / (ep + 1) + reserve > deadline:
            log(f"{tag}: stopping after epoch {ep + 1} to leave time for scoring before the deadline")
            break
    return model


@torch.no_grad()
def score(model, tokens, rows, K, enc, seed, bs=4096):
    """ll [len(rows), K, 2]: log p(row | y) for y = 0, 1 under K orders (the same orders for both labels)."""
    slot_col, slot_pos, allowed, n_cols = enc
    model.eval()
    out = np.zeros((len(rows), K, 2), np.float32)
    for k in range(K):
        for i in range(0, len(rows), bs):
            r = rows[i:i + bs]
            for yv in (0, 1):
                gen = torch.Generator(device=dev).manual_seed(seed * 1000 + k * 7919 + i)   # same order per label
                lab = torch.full((len(r),), yv, device=dev, dtype=torch.long)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    lp = seq_logprob(model, tokens[r], lab, slot_col, slot_pos, allowed, n_cols, gen)
                out[i:i + len(r), k, yv] = lp.float().cpu().numpy()
    return out


def bayes(ll, prior):
    t = np.logaddexp.reduce(ll[:, :, 1].astype(np.float64), axis=1)
    f = np.logaddexp.reduce(ll[:, :, 0].astype(np.float64), axis=1)
    return t - f + np.log(prior / (1 - prior))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--pretrain-epochs", type=int, default=6, help="label-free epochs on all train+test rows (0 = none)")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k-oof", type=int, default=8)
    ap.add_argument("--k-test", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=0, help="log a learning curve on a fixed validation subsample")
    ap.add_argument("--parent", default=None)
    ap.add_argument("--notes", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    art = Path("artifacts") / args.name
    art.mkdir(parents=True, exist_ok=True)
    train_df, test_df = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    y = train_df["is_fraud"].to_numpy().astype(int)
    folds = pd.read_csv("data/folds.csv")["fold"].to_numpy()
    n, nt = len(train_df), len(test_df)

    if args.assemble:
        return assemble(args, art, y, folds, nt)

    torch.manual_seed(args.seed)
    if args.smoke:
        sub = np.random.default_rng(0).choice(n, 6000, replace=False)
        sub_te = np.arange(2000)
        train_df, test_df, y, folds = (train_df.iloc[sub].reset_index(drop=True), test_df.iloc[sub_te],
                                       y[sub], folds[sub])
        n, nt = len(train_df), len(test_df)
        args.pretrain_epochs, args.epochs, args.k_oof, args.k_test = min(args.pretrain_epochs, 1), 1, 2, 2
        args.d, args.layers, args.batch = 64, 2, 256
    full = pd.concat([train_df.drop(columns="is_fraud"), test_df], ignore_index=True)
    toks, slot_col, slot_pos, allowed, n_cols = encode(full)
    S, V = toks.shape[1], allowed.shape[1]
    log(f"device {dev} | rows {n}+{nt} | sequence {S} tokens | vocab {V}")
    tokens = torch.from_numpy(toks).to(dev)
    enc = (torch.from_numpy(slot_col).to(dev), torch.from_numpy(slot_pos).to(dev), torch.from_numpy(allowed).to(dev),
           n_cols)
    labels = torch.from_numpy(np.r_[y, np.full(nt, 2)]).long().to(dev)
    deadline = float(os.environ["KG_DEADLINE"]) if os.environ.get("KG_DEADLINE") else None

    # (1) label-free pretraining on all rows, cached per seed (identical for every fold: no labels involved)
    pre = art / f"pretrain_s{args.seed}.pt"
    model = AOARM(V, S, d=args.d, nl=args.layers).to(dev)
    if args.pretrain_epochs > 0:
        if pre.exists() and not args.smoke:
            model.load_state_dict(torch.load(pre, map_location=dev, weights_only=True))
            log(f"pretrained model loaded from {pre}")
        else:
            unk = torch.full_like(labels, 2)
            all_rows = torch.arange(n + nt, device=dev)
            train(model, tokens, unk, all_rows, args.pretrain_epochs, args.batch, args.lr, enc, args.seed, "pretrain")
            if not args.smoke:
                tmp = pre.with_suffix(".tmp")
                torch.save(model.state_dict(), tmp)
                os.replace(tmp, pre)
    init = {k: v.clone() for k, v in model.state_dict().items()}

    # (2) per fold: fine-tune with labels on the fold's training rows, score its validation rows and the test rows
    for f in (args.folds if args.folds is not None else range(5)):
        if (art / f"fold{f}_oof.npy").exists() and not args.smoke:
            log(f"fold {f}: already done")
            continue
        tr_idx, va_idx = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        model.load_state_dict(init)
        t0 = time.time()
        # reserve for scoring: (K_oof * val + K_test * test) rows x 2 labels, measured below as ~ training speed
        reserve = 0.25 * 3600
        curve = None
        if args.eval_every:
            rs = np.random.default_rng(0)
            ev = np.r_[va_idx[y[va_idx] == 1], rs.choice(va_idx[y[va_idx] == 0], min(30000, int((y[va_idx] == 0).sum())), replace=False)]
            curve = (args.eval_every, torch.from_numpy(ev).to(dev), y[ev], y[tr_idx].mean())
        train(model, tokens, labels, torch.from_numpy(tr_idx).to(dev), args.epochs, args.batch, args.lr, enc,
              args.seed * 100 + f, f"fold {f}", deadline=deadline, reserve=reserve, curve=curve)
        prior = y[tr_idx].mean()
        ll = score(model, tokens, torch.from_numpy(va_idx).to(dev), args.k_oof, enc, args.seed * 10 + f)
        z = bayes(ll, prior)
        from sklearn.metrics import roc_auc_score
        log(f"fold {f}: AUC {roc_auc_score(y[va_idx], z):.5f} (one order "
            f"{roc_auc_score(y[va_idx], ll[:, 0, 1] - ll[:, 0, 0]):.5f}) | {(time.time() - t0) / 60:.1f} min")
        lt = score(model, tokens, torch.arange(n, n + nt, device=dev), args.k_test, enc, args.seed * 10 + 5 + f)
        if args.smoke:
            log("smoke OK (nothing saved)")
            return
        np.save(art / f"fold{f}_idx.npy", va_idx)
        np.save(art / f"fold{f}_test.npy", bayes(lt, prior))
        np.save(art / f"fold{f}_oof.npy", z)            # written last: the runner treats it as "fold done"
        log(f"fold {f}: saved | {(time.time() - t0) / 60:.1f} min")


def assemble(args, art, y, folds, nt):
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, os.environ.get("KGKIT_HOME", ""))
    from kgkit.experiment import Ledger

    oof, test, scores = np.full(len(y), np.nan), np.zeros(nt), []
    for f in range(5):
        idx = np.load(art / f"fold{f}_idx.npy")
        oof[idx] = np.load(art / f"fold{f}_oof.npy")
        test += np.load(art / f"fold{f}_test.npy") / 5
        scores.append(roc_auc_score(y[idx], oof[idx]))
    assert not np.isnan(oof).any()
    cv = roc_auc_score(y, oof)
    log(f"[{args.name}] CV {cv:.5f} | folds " + " ".join(f"{s:.5f}" for s in scores))
    rec = Ledger().log(args.name, cv, fold_scores=scores, model="aoarm", oof=oof, test_pred=test,
                       params={k: getattr(args, k) for k in ("seed", "d", "layers", "pretrain_epochs", "epochs",
                                                             "batch", "lr", "k_oof", "k_test")},
                       features=list(DEC) + TOK, notes=args.notes, parent=args.parent, tags=["aoarm", "generative"])
    log("logged", rec["id"])


if __name__ == "__main__":
    main()
