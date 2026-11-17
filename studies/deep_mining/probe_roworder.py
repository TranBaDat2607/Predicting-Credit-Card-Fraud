"""Row-order leakage probe: label / residual / feature autocorrelation by id, batch periodicity, neighbour features."""
import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
from scipy.special import expit
rng = np.random.default_rng(0)
tr = pd.read_csv(f"{ROOT}/data/train.csv"); te = pd.read_csv(f"{ROOT}/data/test.csv")
y = tr.is_fraud.to_numpy().astype(float)
s = oof0023()
# calibrate the stack logit in-sample (monotone, only for residuals)
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression().fit(s[:, None], y); p = lr.predict_proba(s[:, None])[:, 1]
r = y - p
def ac(v, lag):
    a, b = v[:-lag] - v.mean(), v[lag:] - v.mean()
    return (a * b).mean() / v.var()
n = len(y); se = 1 / np.sqrt(n)
print(f"n={n}, 1/sqrt(n)={se:.2e}")
print("lag | label ac | residual ac | (z-scores)")
for lag in [1, 2, 3, 4, 5, 10, 50, 100, 1000]:
    a1, a2 = ac(y, lag), ac(r, lag)
    print(f"{lag:5d} | {a1:+.5f} ({a1/se:+.1f}) | {a2:+.5f} ({a2/se:+.1f})")
# windowed neighbour residual mean vs own residual (w = +-1..+-50), excluding self
cs = np.r_[0, np.cumsum(r)]
for w in [1, 5, 20, 100, 1000]:
    lo = np.clip(np.arange(n) - w, 0, n); hi = np.clip(np.arange(n) + w + 1, 0, n)
    nb = (cs[hi] - cs[lo] - r) / (hi - lo - 1)
    c = np.corrcoef(nb, r)[0, 1]
    print(f"window +-{w:4d}: corr(neighbour residual mean, own residual) {c:+.5f} (z {c/se:+.1f})")
# feature autocorrelation by id (train and test separately), categorical: P(same as next) vs chance
for df, tag in [(tr, "train"), (te, "test")]:
    out = []
    for col in df.columns:
        if col in ("id", "is_fraud"): continue
        v = df[col].to_numpy()
        if df[col].dtype == object or df[col].dtype == bool or str(df[col].dtype) in ("str", "string") or df[col].nunique() < 30:
            vv = pd.factorize(df[col])[0]
            same = (vv[1:] == vv[:-1]).mean()
            pr = np.bincount(vv) / len(vv); chance = (pr ** 2).sum()
            z = (same - chance) / np.sqrt(chance * (1 - chance) / (len(vv) - 1))
            out.append((col, "cat", same - chance, z))
        else:
            rk = rankdata(v); a = ac(rk.astype(float), 1)
            out.append((col, "num", a, a * np.sqrt(len(v))))
    out.sort(key=lambda x: -abs(x[3]))
    print(f"[{tag}] lag-1 feature dependence, top by |z|:", ", ".join(f"{c}:{d:+.2e}(z{z:+.1f})" for c, k, d, z in out[:8]))
# periodicity: fraud rate and residual by id mod m
for m in [2, 3, 4, 5, 7, 8, 10, 16, 32, 64, 100, 128, 256, 1000, 1024]:
    g = np.arange(n) % m
    cnt = np.bincount(g, minlength=m); sr = np.bincount(g, weights=r, minlength=m); sy = np.bincount(g, weights=y, minlength=m)
    # chi2-like statistic of residual means across residue classes
    var_r = r.var()
    stat = ((sr / cnt) ** 2 * cnt / var_r).sum()
    from scipy.stats import chi2
    print(f"id mod {m:5d}: residual chi2 {stat:8.1f} df {m-1:5d} p={chi2.sf(stat, m-1):.3f} | label-rate range {np.min(sy/cnt):.4f}-{np.max(sy/cnt):.4f}")
