"""Competition metric for playground-series-s6e11: ROC AUC on the predicted probability of is_fraud.

Identical to kgkit.metrics.auc / sklearn.metrics.roc_auc_score; implemented here from ranks
(Mann-Whitney U, ties get average ranks) so the definition is explicit and testable.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def score(y_true, y_pred) -> float:
    """ROC AUC. Higher is better. Ties in y_pred count as half-correct pairs."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_pred, dtype=float).ravel()
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch {y.shape} vs {p.shape}")
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes")
    r = rankdata(p)  # average ranks for ties
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


if __name__ == "__main__":
    print(score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]))  # 0.75
