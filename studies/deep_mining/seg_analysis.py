import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
tr = pd.read_csv(f"{ROOT}/data/train.csv")
y, folds = y_folds(); s = oof0023()
seg = ((tr.auth_method == "No Authentication") & (tr.cvv_retry_count <= 1)).to_numpy()
print(f"segment rows {seg.mean():.3%}, frauds {y[seg].sum()} of {y.sum()} ({y[seg].sum()/y.sum():.1%}), fraud rate {y[seg].mean():.4f} vs out {y[~seg].mean():.4f}")
print(f"0023 AUC within seg {roc_auc_score(y[seg], s[seg]):.5f}, outside {roc_auc_score(y[~seg], s[~seg]):.5f}, overall {roc_auc_score(y, s):.5f}")
# decomposition of AUC: pairs (pos, neg) by segment membership
def pair_auc(sp, sn):
    allv = np.r_[sp, sn]; r = rankdata(allv); n1 = len(sp)
    return (r[:n1].sum() - n1*(n1+1)/2) / (n1*len(sn))
P1, P0 = s[(y==1)&seg], s[(y==1)&~seg]; N1, N0 = s[(y==0)&seg], s[(y==0)&~seg]
tot = (len(P1)+len(P0))*(len(N1)+len(N0))
for a, A_ in [("pos in seg", P1), ("pos out", P0)]:
    for b, B_ in [("neg in seg", N1), ("neg out", N0)]:
        w = len(A_)*len(B_)/tot; au = pair_auc(A_, B_)
        print(f"  {a:10s} x {b:10s}: pair share {w:.3f} AUC {au:.5f} -> lost AUC {w*(1-au)*1e5:7.1f}u")
# per cvv x auth cell
tr["s"] = s; tr["y"] = y
g = tr.groupby(["auth_method", "cvv_retry_count"])
rows = []
for (a, c), d in g:
    if d.y.sum() >= 20 and (d.y == 0).sum() > 20:
        rows.append((a, c, len(d), int(d.y.sum()), roc_auc_score(d.y, d.s)))
print(pd.DataFrame(rows, columns=["auth", "cvv", "n", "frauds", "auc_within"]).sort_values("frauds", ascending=False).to_string(index=False))
