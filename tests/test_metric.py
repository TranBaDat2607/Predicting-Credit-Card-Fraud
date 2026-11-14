import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import score  # noqa: E402


def test_hand_computed():
    # positives score 0.35 and 0.8; negatives 0.1 and 0.4.
    # pairs (pos, neg): (0.35>0.1) yes, (0.35>0.4) no, (0.8>0.1) yes, (0.8>0.4) yes -> 3/4
    assert score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


def test_ties_count_half():
    # one pos, one neg with equal scores -> 0.5
    assert score([0, 1], [0.3, 0.3]) == pytest.approx(0.5)
    # pos 0.5 vs negs (0.5 tie, 0.2 win) -> (0.5 + 1) / 2
    assert score([1, 0, 0], [0.5, 0.5, 0.2]) == pytest.approx(0.75)


def test_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.02
    p = np.round(rng.random(5000) + y * 0.3, 2)  # rounding creates ties
    assert score(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)


def test_perfect_and_inverted():
    assert score([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) == 1.0
    assert score([0, 1, 0, 1], [0.9, 0.1, 0.8, 0.2]) == 0.0
