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


def test_select_clips_spreads_over_scenes_and_fills_budget():
    from app.pipeline import select_clips

    spans = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 40), (40, 46.8)]
    keys = [0.5, 1.0, 1.5, 11.0, 15.5, 17.5, 27.0, 35.5, 41.5, 44.0]  # dense cluster in the first scene
    budget = 0.15 * 46.8
    clips = select_clips(keys, spans, budget)
    total = sum(c["end"] - c["start"] for c in clips)
    assert abs(total - budget) < 1e-6  # budget used exactly
    assert len(clips) >= 4 and len({c["scene"] for c in clips}) >= 4  # several parts of the video
    assert clips[0]["keyframes"] == 3  # the dense group is one clip, not three
    for c in clips:  # inside its scene, sensible length, in time order without overlap
        a, b = spans[c["scene"]]
        assert a - 1e-9 <= c["start"] < c["end"] <= b + 1e-9
        assert c["end"] - c["start"] <= 4.0 + 1e-9
    assert all(p["end"] <= q["start"] + 1e-9 for p, q in zip(clips, clips[1:]))
    assert select_clips(keys, spans, budget) == clips  # deterministic


def test_select_clips_single_scene_video():
    from app.pipeline import select_clips

    clips = select_clips([1.0, 1.2, 1.4], [(0.0, 8.0)], 1.2)
    assert len(clips) == 1 and abs(clips[0]["end"] - clips[0]["start"] - 1.2) < 1e-9
