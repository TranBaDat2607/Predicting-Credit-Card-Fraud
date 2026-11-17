"""RTD-pretrained column-token transformer member (backlog #22; S6E10 9th / 11th, "Q-FT v2").

Every row is a set of 24 column tokens (+ CLS); no positional order. Token embedding = value embedding + column
embedding + a periodic embedding of the token's quantile position (numeric columns only).

1. Label-free pretraining on train + test rows (time budget):
   - masked-token reconstruction (tied output embeddings, softmax over the column's own vocabulary)
   - replaced-token detection (RTD): half the replacements drawn from the column's marginal (in-batch shuffle),
     half near-value (token id +/- 1..NEAR in the column's value order)
   Epoch 1 is linear warm-up and times the epoch; the budget then fixes the epoch count and a cosine decay.
2. Fine-tune per fold, fixed epochs (no early stopping, no selection on the scored fold): CLS -> logit, BCE,
   exponential LR decay. OOF = held-out fold logits; test = mean of the fold models' logits.

Local smoke test:  python src/train_rtd.py --data work/rtd_ds/rtd_tokens.npz --out work/rtd_smoke --device cpu \
                     --max-rows 20000 --d 32 --layers 1 --heads 4 --pretrain-minutes 0.3 --ft-epochs 1 --folds 0
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

P_MASK, P_REP, NEAR, NF = 0.15, 0.15, 3, 16


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.p = h, drop
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.qn, self.kn = nn.LayerNorm(d // h), nn.LayerNorm(d // h)       # QK-norm
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(self.qn(q), self.kn(k), v, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.ff(self.ln2(x)))


class Net(nn.Module):
    def __init__(self, vocab, tok_q, is_num, d, layers, heads, drop):
        super().__init__()
        V, C = int(vocab.sum()), len(vocab)
        self.register_buffer("offsets", torch.tensor(np.concatenate([[0], np.cumsum(vocab)[:-1]]), dtype=torch.long))
        self.register_buffer("vocab", torch.tensor(vocab, dtype=torch.long))
        self.register_buffer("tok_q", torch.tensor(tok_q, dtype=torch.float32))
        self.register_buffer("is_num", torch.tensor(is_num, dtype=torch.float32))
        self.emb = nn.Embedding(V, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.col = nn.Parameter(torch.randn(C + 1, d) * 0.02)               # [0] = CLS position
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.mask = nn.Parameter(torch.randn(C, d) * 0.02)                  # per-column [MASK]
        self.freq = nn.Parameter(torch.exp(torch.linspace(0, math.log(256.0), NF)))
        self.num = nn.Linear(2 * NF, d)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.rtd = nn.Linear(d, 1)
        self.mlm_bias = nn.Parameter(torch.zeros(V))
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, 1))

    def encode(self, tok, masked=None):
        gid = tok + self.offsets                                            # (B, C) global ids
        e = self.emb(gid)
        ang = 2 * math.pi * self.tok_q[gid].unsqueeze(-1) * self.freq      # (B, C, NF)
        e = e + self.num(torch.cat([ang.sin(), ang.cos()], -1)) * self.is_num[None, :, None]
        if masked is not None:
            e = torch.where(masked.unsqueeze(-1), self.mask[None].expand_as(e).to(e.dtype), e)
        e = e + self.col[None, 1:]
        x = torch.cat([(self.cls + self.col[None, :1]).expand(len(tok), -1, -1).to(e.dtype), e], 1)
        for b in self.blocks:
            x = b(x)
        return self.ln(x)

    def mlm_loss(self, h, tok, masked):
        """CE over each masked cell's own column vocabulary, output embeddings tied to the input table."""
        tot, n = 0.0, 0
        for c in range(tok.shape[1]):
            m = masked[:, c]
            k = int(m.sum())
            if k == 0:
                continue
            o, V = int(self.offsets[c]), int(self.vocab[c])
            logits = h[m, c] @ self.emb.weight[o:o + V].T + self.mlm_bias[o:o + V]
            tot = tot + F.cross_entropy(logits.float(), tok[m, c], reduction="sum")
            n += k
        return tot / max(n, 1)


def corrupt(tok, vocab):
    B, C = tok.shape
    r = torch.rand(B, C, device=tok.device)
    masked = r < P_MASK
    sel = (r >= P_MASK) & (r < P_MASK + P_REP)
    marg = tok.gather(0, torch.argsort(torch.rand(B, C, device=tok.device), dim=0))
    step = torch.randint(1, NEAR + 1, (B, C), device=tok.device) * (torch.randint(0, 2, (B, C), device=tok.device) * 2 - 1)
    near = torch.minimum((tok + step).clamp(min=0), vocab[None] - 1)
    new = torch.where(torch.rand(B, C, device=tok.device) < 0.5, near, marg)
    out = torch.where(sel, new, tok)
    return out, masked, (out != tok) & ~masked


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def pretrain(net, tok_all, args, dev, amp):
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    n, bs = len(tok_all), args.batch
    spe = math.ceil(n / bs)
    budget = args.pretrain_minutes * 60
    total_epochs, t0, ep = None, time.time(), 0
    while True:
        ep += 1
        te = time.time()
        perm = torch.randperm(n, device=dev)
        net.train()
        sm, sr = 0.0, 0.0
        for i in range(spe):
            if total_epochs is None:
                lr = args.lr * (i + 1) / spe                                   # warm-up over epoch 1
            else:
                prog = ((ep - 2) * spe + i) / max(1, (total_epochs - 1) * spe)
                lr = args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0))))
            for g in opt.param_groups:
                g["lr"] = lr
            tok = tok_all[perm[i * bs:(i + 1) * bs]]
            ct, masked, rep = corrupt(tok, net.vocab)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                h = net.encode(ct, masked)[:, 1:]
                lm = net.mlm_loss(h, tok, masked)
                lr_logit = net.rtd(h).squeeze(-1).float()
                keep = ~masked
                lrtd = F.binary_cross_entropy_with_logits(lr_logit[keep], rep[keep].float())
                loss = lm + args.rtd_w * lrtd
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sm += float(lm.detach()); sr += float(lrtd.detach())
        dt = time.time() - te
        if total_epochs is None:
            total_epochs = max(2, int(budget // dt))
            log(f"epoch 1 took {dt:.0f}s -> {total_epochs} pretraining epochs in the {args.pretrain_minutes:.0f} min budget")
        log(f"pretrain ep {ep}/{total_epochs} mlm {sm / spe:.4f} rtd {sr / spe:.4f} lr {lr:.2e} ({dt:.0f}s)")
        if ep % 20 == 0 or ep >= total_epochs:
            torch.save(net.state_dict(), os.path.join(args.out, f"enc_s{args.seed}.pt"))
        if ep >= total_epochs:
            break
    return {"pretrain_epochs": ep, "pretrain_s": round(time.time() - t0)}


@torch.no_grad()
def predict(net, tok, dev, amp, bs=8192):
    net.eval()
    out = []
    for i in range(0, len(tok), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out.append(net.head(net.encode(tok[i:i + bs])[:, 0]).squeeze(-1).float())
    return torch.cat(out).cpu().numpy()


def finetune(state, mk, tok_tr, y, fold, tok_te, args, dev, amp):
    oof = np.full(len(y), np.nan, np.float32)
    test = np.zeros(len(tok_te), np.float64)
    fold_auc = {}
    folds = [int(f) for f in args.folds.split(",")]
    for k in folds:
        torch.manual_seed(args.seed * 100 + k)
        net = mk().to(dev)
        net.load_state_dict(state)
        tr_idx = torch.tensor(np.where(fold != k)[0], device=dev)
        va = np.where(fold == k)[0]
        yt = torch.tensor(y, device=dev, dtype=torch.float32)
        head = list(net.head.parameters())
        body = [p for n_, p in net.named_parameters() if not n_.startswith("head.")]
        opt = torch.optim.AdamW([{"params": body, "lr": args.ft_lr}, {"params": head, "lr": args.ft_lr * 10}],
                                weight_decay=0.01)
        base = [g["lr"] for g in opt.param_groups]
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        bs = args.ft_batch
        spe = math.ceil(len(tr_idx) / bs)
        total = spe * args.ft_epochs
        step = 0
        for ep in range(args.ft_epochs):
            net.train()
            perm = tr_idx[torch.randperm(len(tr_idx), device=dev)]
            for i in range(spe):
                decay = args.ft_decay ** (step / total)                         # exponential decay to ft_decay
                for g, b in zip(opt.param_groups, base):
                    g["lr"] = b * decay
                bi = perm[i * bs:(i + 1) * bs]
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    logit = net.head(net.encode(tok_tr[bi])[:, 0]).squeeze(-1).float()
                    loss = F.binary_cross_entropy_with_logits(logit, yt[bi])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                step += 1
            p = predict(net, tok_tr[torch.tensor(va, device=dev)], dev, amp)
            log(f"fold {k} ft ep {ep + 1}/{args.ft_epochs} val AUC {auc(y[va], p):.5f} (diagnostic; fixed epochs)")
        oof[va] = p
        fold_auc[k] = auc(y[va], p)
        test += predict(net, tok_te, dev, amp) / len(folds)
        log(f"fold {k} done: AUC {fold_auc[k]:.5f}")
    return oof, test.astype(np.float32), fold_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rtd-w", type=float, default=5.0)
    ap.add_argument("--pretrain-minutes", type=float, default=180)
    ap.add_argument("--init", default="", help="resume pretraining from an encoder checkpoint")
    ap.add_argument("--ft-epochs", type=int, default=4)
    ap.add_argument("--ft-lr", type=float, default=1e-4)
    ap.add_argument("--ft-decay", type=float, default=0.1)
    ap.add_argument("--ft-batch", type=int, default=1024)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--max-rows", type=int, default=0, help="smoke test: use only the first N train rows")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device)
    amp = dev.type == "cuda"
    z = np.load(args.data, allow_pickle=True)
    tok, y, fold = z["tok"].astype(np.int64), z["y"].astype(np.int64), z["fold"].astype(np.int64)
    n_tr = len(y)
    tok_tr, tok_te = tok[:n_tr], tok[n_tr:]
    if args.max_rows:
        tok_tr, y, fold, tok_te = tok_tr[:args.max_rows], y[:args.max_rows], fold[:args.max_rows], tok_te[:args.max_rows // 2]
    log(f"device {dev} | train {len(tok_tr)} test {len(tok_te)} | vocab {int(z['vocab'].sum())} | seed {args.seed}")
    mk = lambda: Net(z["vocab"], z["tok_q"], z["is_num"], args.d, args.layers, args.heads, args.drop)
    net = mk().to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev))
        log("resumed encoder from", args.init)
    log(f"params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M")
    T_tr = torch.tensor(tok_tr, device=dev)
    T_te = torch.tensor(tok_te, device=dev)
    info = pretrain(net, torch.cat([T_tr, T_te]), args, dev, amp) if args.pretrain_minutes > 0 else {}
    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    del net
    oof, test, fold_auc = finetune(state, mk, T_tr, y, fold, T_te, args, dev, amp)
    np.save(os.path.join(args.out, f"oof_s{args.seed}.npy"), oof)
    np.save(os.path.join(args.out, f"test_s{args.seed}.npy"), test)
    done = ~np.isnan(oof)
    info.update({"seed": args.seed, "fold_auc": fold_auc, "oof_auc": auc(y[done], oof[done]),
                 "args": vars(args)})
    json.dump(info, open(os.path.join(args.out, f"meta_s{args.seed}.json"), "w"), indent=1)
    log(f"seed {args.seed} OOF AUC {info['oof_auc']:.5f} | folds {fold_auc}")


if __name__ == "__main__":
    main()
