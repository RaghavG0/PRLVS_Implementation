import itertools

import numpy as np

from app.kts import default_segments, segment
from app.knapsack import knapsack


def test_kts_finds_planted_change_points():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(4, 64))
    X = np.concatenate([c + 0.05 * rng.normal(size=(n, 64)) for c, n in zip(centres, (12, 7, 20, 9))])
    assert segment(X, 4) == [(0, 11), (12, 18), (19, 38), (39, 47)]


def test_kts_segments_cover_every_frame():
    X = np.random.default_rng(1).normal(size=(57, 16))
    b = segment(X, default_segments(57))
    assert b[0][0] == 0 and b[-1][1] == 56 and len(b) == 6
    assert all(b[i][1] + 1 == b[i + 1][0] for i in range(len(b) - 1))


def test_knapsack_matches_brute_force():
    rng = np.random.default_rng(2)
    for _ in range(50):
        n = int(rng.integers(1, 8))
        v, w, cap = rng.random(n), rng.integers(1, 20, n), int(rng.integers(5, 40))
        best = max(
            (sum(v[i] for i in s) for r in range(n + 1) for s in itertools.combinations(range(n), r) if sum(w[i] for i in s) <= cap),
        )
        chosen = knapsack(v, w, cap)
        assert sum(w[i] for i in chosen) <= cap
        assert abs(sum(v[i] for i in chosen) - best) < 1e-9
