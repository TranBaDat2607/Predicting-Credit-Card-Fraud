"""Build the TabPFN-3.5 input matrix (recon #21 / S6E9 2nd place) as one npz the GPU kernel reads.

All features are leakage-free or out-of-fold, so the matrix can be shipped as a static Kaggle dataset
and TabPFN does its own in-context learning on the frozen folds:
  - 19 raw numeric + bool columns (bools -> int)
  - 5 categorical columns, ordinal-encoded on the train+test union (indices in `cat_idx`)
  - 18 GPT-2 BPE token features: first-token id, last-token id, token count for each of the 6
    continuous columns (deterministic transform of the exact CSV string -> no target, no leakage)
  - 1 out-of-fold LM LLR column (artifacts/0016_lm-tf-s11 oof/test), the S6E9 "LLR input"

Run: python src/make_tabpfn_inputs.py  -> work/tabpfn_ds/tabpfn_inputs.npz
"""
import sys, pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train_gbdt import TE_CONT  # the 6 continuous columns used for BPE/token features

CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL_COLS = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
             "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
NUM_COLS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
            "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
            "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
ID, TARGET = "id", "is_fraud"
LM_MEMBER = "0016_lm-tf-s11"


def token_feats(s_tr: pd.Series, s_te: pd.Series):
    """first-token id, last-token id, token count for the exact CSV string (leading space), GPT-2 BPE."""
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    vals = pd.unique(pd.concat([s_tr, s_te]))
    toks = {v: enc.encode(" " + v) for v in vals}
    first = {v: t[0] for v, t in toks.items()}
    last = {v: t[-1] for v, t in toks.items()}
    ntok = {v: len(t) for v, t in toks.items()}
    out = {}
    for name, m in (("first", first), ("last", last), ("n", ntok)):
        out[name] = (s_tr.map(m).to_numpy(np.int64), s_te.map(m).to_numpy(np.int64))
    return out


def main():
    tr = pd.read_csv(ROOT / "data/train.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    folds = pd.read_csv(ROOT / "data/folds.csv")
    assert (tr[ID].to_numpy() == folds[ID].to_numpy()).all(), "fold/train id order mismatch"
    # raw CSV strings for tokenisation (same row order as the frames above)
    s_tr = pd.read_csv(ROOT / "data/train.csv", dtype=str, usecols=[ID] + TE_CONT)
    s_te = pd.read_csv(ROOT / "data/test.csv", dtype=str, usecols=[ID] + TE_CONT)
    assert (s_tr[ID].astype(np.int64).to_numpy() == tr[ID].to_numpy()).all()

    cols, cat_idx = [], []
    Xtr_parts, Xte_parts = [], []

    def add(name, a_tr, a_te, is_cat=False):
        if is_cat:
            cat_idx.append(len(cols))
        cols.append(name)
        Xtr_parts.append(np.asarray(a_tr, dtype=np.float32).reshape(-1, 1))
        Xte_parts.append(np.asarray(a_te, dtype=np.float32).reshape(-1, 1))

    # numeric + bool
    for c in NUM_COLS:
        add(c, tr[c].to_numpy(float), te[c].to_numpy(float))
    for c in BOOL_COLS:
        add(c, tr[c].astype(int).to_numpy(), te[c].astype(int).to_numpy())
    # categorical: ordinal-encode on union
    for c in CAT_COLS:
        cats = pd.Index(pd.unique(pd.concat([tr[c], te[c]]).astype(str)))
        m = {v: i for i, v in enumerate(cats)}
        add(c, tr[c].astype(str).map(m).to_numpy(), te[c].astype(str).map(m).to_numpy(), is_cat=True)
    # BPE token features (deterministic, leakage-free)
    for c in TE_CONT:
        tf = token_feats(s_tr[c], s_te[c])
        for name in ("first", "last", "n"):
            a_tr, a_te = tf[name]
            is_cat = name in ("first", "last")  # token ids are categorical; count is ordinal
            add(f"bpe_{name}_{c}", a_tr, a_te, is_cat)
    # out-of-fold LM LLR column
    oof = np.load(ROOT / f"artifacts/{LM_MEMBER}/oof.npy")
    tep = np.load(ROOT / f"artifacts/{LM_MEMBER}/test.npy")
    assert oof.shape[0] == len(tr) and tep.shape[0] == len(te)
    add(f"llr_{LM_MEMBER}", oof, tep)

    Xtr = np.concatenate(Xtr_parts, axis=1)
    Xte = np.concatenate(Xte_parts, axis=1)
    y = tr[TARGET].to_numpy(np.int8)
    fold = folds["fold"].to_numpy(np.int8)

    out_dir = ROOT / "work/tabpfn_ds"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "tabpfn_inputs.npz"
    np.savez_compressed(
        out, Xtr=Xtr, Xte=Xte, y=y, fold=fold,
        id_tr=tr[ID].to_numpy(np.int64), id_te=te[ID].to_numpy(np.int64),
        colnames=np.array(cols), cat_idx=np.array(cat_idx, dtype=np.int64),
    )
    pos = int(y.sum())
    print(f"wrote {out}")
    print(f"  Xtr {Xtr.shape}  Xte {Xte.shape}  cols {len(cols)}  cat_idx {cat_idx}")
    print(f"  positives {pos} ({pos/len(y):.4%})  folds {np.bincount(fold).tolist()}")
    print(f"  size {out.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
