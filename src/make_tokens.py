"""Tokenise every row as a set of 24 column tokens for the RTD-pretrained column transformer (backlog #22,
reports/series_recon_2026-11-16.md #3; S6E10 9th / 11th "Q-FT v2").

Per column, built on train+test (label-free): a value seen >= MIN_COUNT times keeps its own token; rarer values
share one of N_BINS quantile-bin tokens. Tokens of a column are ordered by value (bins sit at the median of their
rare values), so "id +/- k" is a near value: the RTD near-value corruption relies on that order. Every token also
carries a representative quantile position in [0, 1] (`tok_q`) for the numeric embedding; categorical columns get
0 there and `is_num` = 0.

Writes work/rtd_ds/rtd_tokens.npz:
  tok      (n_train + n_test, 24) uint16  local token id per column
  offsets  (24,) int64                    global id = offsets[c] + tok[:, c]
  vocab    (24,) int64
  tok_q    (V,) float32                   quantile position of each global token (numeric columns)
  is_num   (24,) int8
  y (n_train,) int8, fold (n_train,) int8, id_tr, id_te, colnames
"""
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
MIN_COUNT, N_BINS = 3, 256
ID, TARGET = "id", "is_fraud"


def column_tokens(v: pd.Series, numeric: bool):
    """local ids (ordered by value), vocab size, per-token quantile position."""
    if not numeric:
        cats = sorted(pd.unique(v.astype(str)))
        m = {c: i for i, c in enumerate(cats)}
        return v.astype(str).map(m).to_numpy(np.int64), len(cats), np.zeros(len(cats), np.float32)
    x = v.to_numpy(float)
    vc = pd.Series(x).value_counts()
    keep = set(vc.index[vc >= MIN_COUNT])
    rare = ~pd.Series(x).isin(keep).to_numpy()
    # quantile bins over the whole column, used only for rare values
    edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)))
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    # token keys: ("v", value) for kept values, ("b", bin) for rare ones; position = value or bin's rare median
    pos = {}
    for val in keep:
        pos[("v", val)] = val
    rb = pd.Series(x[rare]).groupby(b[rare]).median()
    for bi, med in rb.items():
        pos[("b", int(bi))] = med
    keys = sorted(pos, key=lambda k: (pos[k], k[0]))
    kid = {k: i for i, k in enumerate(keys)}
    ids = np.empty(len(x), np.int64)
    ids[~rare] = pd.Series(x[~rare]).map(lambda t: kid[("v", t)]).to_numpy()
    ids[rare] = pd.Series(b[rare]).map(lambda t: kid[("b", int(t))]).to_numpy()
    # quantile position of each token = mean empirical CDF of its rows
    cdf = pd.Series(x).rank(method="average").to_numpy() / len(x)
    q = pd.Series(cdf).groupby(ids).mean().reindex(range(len(keys))).to_numpy(np.float32)
    return ids, len(keys), q


def main():
    tr = pd.read_csv(ROOT / "data/train.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    folds = pd.read_csv(ROOT / "data/folds.csv")
    assert (tr[ID].to_numpy() == folds[ID].to_numpy()).all()
    cols = [c for c in tr.columns if c not in (ID, TARGET)]
    al = pd.concat([tr[cols], te[cols]], ignore_index=True)
    toks, vocab, qs, is_num = [], [], [], []
    for c in cols:
        numeric = pd.api.types.is_numeric_dtype(al[c]) and not pd.api.types.is_bool_dtype(al[c]) and al[c].nunique() > 2
        ids, V, q = column_tokens(al[c], numeric)
        toks.append(ids); vocab.append(V); qs.append(q); is_num.append(int(numeric))
        print(f"{c:30s} {'num' if numeric else 'cat'} vocab {V}")
    tok = np.stack(toks, 1)
    assert tok.max() < 65535
    vocab = np.array(vocab, np.int64)
    offsets = np.concatenate([[0], np.cumsum(vocab)[:-1]])
    out = ROOT / "work/rtd_ds"; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "rtd_tokens.npz", tok=tok.astype(np.uint16), offsets=offsets, vocab=vocab,
                        tok_q=np.concatenate(qs).astype(np.float32), is_num=np.array(is_num, np.int8),
                        y=tr[TARGET].to_numpy(np.int8), fold=folds["fold"].to_numpy(np.int8),
                        id_tr=tr[ID].to_numpy(np.int64), id_te=te[ID].to_numpy(np.int64), colnames=np.array(cols))
    print(f"total vocab {vocab.sum()} | tok {tok.shape} | {(out / 'rtd_tokens.npz').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
