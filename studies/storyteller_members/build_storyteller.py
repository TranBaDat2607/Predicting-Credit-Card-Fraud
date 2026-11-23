"""Assemble a Storyteller GPT-2 run (mojjeed's kernel output) into OOF / test members in train/test order.
member = mean over field orders of log p(x|y=1) - log p(x|y=0) (the notebook's auc_mean_llr readout)."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
d, out, part = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "oof"
y = pd.read_csv("data/train.csv", usecols=["is_fraud"]).is_fraud.to_numpy()
fo = pd.read_csv("data/folds.csv")["fold"].to_numpy()
if part == "oof":
    m = np.full(len(y), np.nan)
    for k in range(5):
        idx = np.load(f"{d}/parts/gpt2tf_f{k}_val_idx.npy"); sc = np.load(f"{d}/parts/gpt2tf_f{k}_oof_scores.npy")
        assert set(np.unique(fo[idx])) == {k}, f"fold {k}: val rows are not our fold {k}"
        assert (fo == k).sum() == len(idx)
        m[idx] = (sc[..., 1] - sc[..., 0]).astype(np.float64).mean(1)
    assert np.isfinite(m).all()
    print("OOF AUC", round(roc_auc_score(y, m), 5), "per fold", [round(roc_auc_score(y[fo == k], m[fo == k]), 5) for k in range(5)])
else:
    m = np.mean([(lambda s: (s[..., 1] - s[..., 0]).astype(np.float64).mean(1))(np.load(f"{d}/parts/gpt2tf_f{k}_test_scores.npy")) for k in range(5)], 0)
    print("test", m.shape)
np.save(out, m)
