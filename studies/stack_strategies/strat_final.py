"""Final fits for stacking-strategy candidates: fit on all OOF rows, predict the test set.

    python work/dm/strat_final.py check          # base at C=0.03 (0023's C_final) must reproduce 0023's test ranking
    python work/dm/strat_final.py cbag [--pool full|nowide]
Test-side views mirror the OOF side: logit-rank over the test set, z-scored with the OOF mean/std (stack_cache.py);
cbag z-scores each C's test margins over the test set, as each fold's OOF margins were z-scored over that fold.
-> work/dm/strat/final_<pool>_<strategy>_test.npy
"""
import sys, numpy as np
sys.path.insert(0, "studies/stack_strategies")
from scipy.stats import spearmanr
from stack_strategies import load, newton, CS, WIDE, ROOT

z = np.load(f"{ROOT}/work/dm/stack0023_cache.npz")


def views(pool):
    names = list(z["names"]); keep = [i for i, n in enumerate(names) if pool == "full" or n not in WIDE]
    Xo, Xt = z["Xo"][:, keep].astype(np.float64), z["Xt"][:, keep].astype(np.float64)
    mu, sd = Xo.mean(0), Xo.std(0)
    return (Xo - mu) / sd, (Xt - mu) / sd, z["y"].astype(np.float64)


def fit_predict(X, y, Xt, C, w0=None, b0=None):
    w, b, it, _ = newton(X, y, np.eye(X.shape[1]) / C, None, w0, b0)
    return Xt @ w + b, w, b


if __name__ == "__main__":
    what = sys.argv[1]; pool = sys.argv[sys.argv.index("--pool") + 1] if "--pool" in sys.argv else "full"
    X, Xt, y = views(pool)
    if what == "check":
        t, _, _ = fit_predict(X, y, Xt, 0.03)
        ref = np.load(f"{ROOT}/artifacts/0023_stack-pub-all-q17-nosameer/test.npy")
        rho = spearmanr(t, ref)[0]
        print(f"base C=0.03 exact vs 0023 test: Spearman {rho:.8f}, 1-rho {1-rho:.2e}, corr {np.corrcoef(t, ref)[0,1]:.8f}")
    elif what == "cbag":
        out, w0, b0 = 0, None, None
        for C in sorted(CS):
            t, w0, b0 = fit_predict(X, y, Xt, C, w0, b0); out = out + (t - t.mean()) / t.std()
        out = out / len(CS)
        np.save(f"{ROOT}/work/dm/strat/final_{pool}_cbag_test.npy", out)
        ref = np.load(f"{ROOT}/artifacts/0023_stack-pub-all-q17-nosameer/test.npy")
        print(f"cbag ({pool}) test saved; Spearman with 0023 test {spearmanr(out, ref)[0]:.6f}")
