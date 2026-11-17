"""Class-specific memorization: do synthetic rows copy fields from ORIGINAL rows of the same class more than chance?
For each synthetic row: max number of exactly matching columns (of 24) with any original fraud row (340), vs with
equal-size random subsets of original legit rows. Signal = class-specific excess."""
import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
import time
tr = pd.read_csv(f"{ROOT}/data/train.csv"); te = pd.read_csv(f"{ROOT}/data/test.csv")
og = pd.read_csv(f"{ROOT}/data/original/credit_card_fraud_2026.csv")
cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
syn = pd.concat([tr[cols], te[cols]], ignore_index=True)
# integer-code every column on the union of values
S = np.zeros((len(syn), len(cols)), np.int32); O = np.zeros((len(og), len(cols)), np.int32)
for j, c in enumerate(cols):
    u = pd.concat([syn[c].astype(str), og[c].astype(str)])
    codes, uniq = pd.factorize(u)
    S[:, j] = codes[:len(syn)]; O[:, j] = codes[len(syn):]
yo = og.is_fraud.to_numpy()
hi_idx = [cols.index(c) for c in ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
                                  "velocity_score", "merchant_risk_score"]]
def max_match(S, Oset, idx):
    out = np.zeros(len(S), np.int8); arg = np.zeros(len(S), np.int32)
    Ss = S[:, idx]; Os = Oset[:, idx]
    for st in range(0, len(S), 20000):
        blk = Ss[st:st + 20000]
        m = (blk[:, None, :] == Os[None, :, :]).sum(2)  # (b, nO)
        out[st:st + 20000] = m.max(1); arg[st:st + 20000] = m.argmax(1)
    return out, arg
rng = np.random.default_rng(0)
Of = O[yo == 1]; Ol = O[yo == 0]
t = time.time()
res = {}
for tag, idx in [("hi6", hi_idx), ("all24", list(range(len(cols))))]:
    mf, _ = max_match(S, Of, idx)
    ml = [max_match(S, Ol[rng.choice(len(Ol), len(Of), replace=False)], idx)[0] for _ in range(3)]
    ml = np.mean(ml, 0)
    res[tag] = (mf, ml)
    print(f"[{tag}] {time.time()-t:.0f}s")
y = tr.is_fraud.to_numpy()
ntr = len(tr)
for tag, (mf, ml) in res.items():
    d = mf[:ntr].astype(float) - ml[:ntr]
    print(f"[{tag}] mean max-match with orig fraud: syn fraud {mf[:ntr][y==1].mean():.3f} syn legit {mf[:ntr][y==0].mean():.3f} | "
          f"with orig legit subsets: syn fraud {ml[:ntr][y==1].mean():.3f} syn legit {ml[:ntr][y==0].mean():.3f}")
    print(f"   AUC(mf)={roc_auc_score(y, mf[:ntr]):.4f}  AUC(mf-ml)={roc_auc_score(y, d):.4f}")
    np.save(f"{ROOT}/work/dm/memo_{tag}.npy", np.stack([mf, ml], 1))
