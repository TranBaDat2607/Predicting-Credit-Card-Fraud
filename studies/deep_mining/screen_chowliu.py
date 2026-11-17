"""Alternative generator family (cheap): class-conditional Chow-Liu tree Bayesian networks over discretized columns
(numerics -> 32 quantile bins, others as-is), fitted per fold on the training part only. Member = log P(x|y=1) -
log P(x|y=0). Also a class-conditional pairwise 'tree + naive' variant. Laplace smoothing."""
import sys, time; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
from scipy.sparse.csgraph import minimum_spanning_tree
tr = pd.read_csv(f"{ROOT}/data/train.csv"); te = pd.read_csv(f"{ROOT}/data/test.csv")
cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
A = pd.concat([tr[cols], te[cols]], ignore_index=True)
D = np.zeros((len(A), len(cols)), np.int32); card = []
for j, c in enumerate(cols):
    v = A[c]
    if v.nunique() > 32 and v.dtype != object and str(v.dtype) not in ("str", "string"):
        q = np.unique(np.quantile(v.iloc[:len(tr)], np.linspace(0, 1, 33)[1:-1]))
        D[:, j] = np.searchsorted(q, v.to_numpy(), side="right")
    else:
        D[:, j] = pd.factorize(v.astype(str))[0]
    card.append(D[:, j].max() + 1)
n = len(tr); y, folds = y_folds(); p = len(cols)
def fit_tree(Dc, a=1.0):
    """Chow-Liu on rows Dc; returns (root, parent list, log-CPTs)"""
    N = len(Dc); MI = np.zeros((p, p))
    marg = [np.bincount(Dc[:, j], minlength=card[j]) + a for j in range(p)]
    for i in range(p):
        for j in range(i + 1, p):
            joint = np.bincount(Dc[:, i] * card[j] + Dc[:, j], minlength=card[i] * card[j]).reshape(card[i], card[j]) + a / (card[i]*card[j])
            pj = joint / joint.sum(); pi_ = pj.sum(1, keepdims=True); pj_ = pj.sum(0, keepdims=True)
            MI[i, j] = MI[j, i] = (pj * np.log(pj / (pi_ * pj_))).sum()
    T = minimum_spanning_tree(-MI).toarray(); adj = (T != 0) | (T.T != 0)
    parent = [-1] * p; seen = {0}; stack = [0]
    while stack:
        u = stack.pop()
        for v in np.flatnonzero(adj[u]):
            if v not in seen: parent[v] = u; seen.add(v); stack.append(v)
    cpt = []
    for j in range(p):
        if parent[j] < 0:
            cpt.append(np.log(marg[j] / marg[j].sum()))
        else:
            q = parent[j]
            joint = np.bincount(Dc[:, q] * card[j] + Dc[:, j], minlength=card[q] * card[j]).reshape(card[q], card[j]) + a
            cpt.append(np.log(joint / joint.sum(1, keepdims=True)))
    return parent, cpt
def loglik(model, Dx):
    parent, cpt = model; ll = np.zeros(len(Dx))
    for j in range(p):
        ll += cpt[j][Dx[:, j]] if parent[j] < 0 else cpt[j][Dx[:, parent[j]], Dx[:, j]]
    return ll
oof = np.zeros(n); t = time.time()
for k in range(5):
    trm = np.flatnonzero(folds != k)
    m1 = fit_tree(D[trm][y[trm] == 1]); m0 = fit_tree(D[trm][y[trm] == 0])
    va = np.flatnonzero(folds == k)
    oof[va] = loglik(m1, D[va]) - loglik(m0, D[va])
    print(f"fold {k} AUC {roc_auc_score(y[va], oof[va]):.5f} | {time.time()-t:.0f}s", flush=True)
print(f"Chow-Liu class-conditional LLR OOF AUC {roc_auc_score(y, oof):.5f}")
np.save(f"{ROOT}/work/dm/chowliu_oof.npy", oof)
compare(nested_stack(logit_rank(oof)), label="stack refit 0023 + Chow-Liu LLR")
