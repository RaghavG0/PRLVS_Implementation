import itertools

import numpy as np

from src.evaluation.summe_protocol import (
    evaluate_summary,
    f_score,
    keyframes_to_scores,
    knapsack,
    rank_correlation,
    scores_to_summary,
    upsample_scores,
)


def brute_force(values, weights, cap):
    best, best_set = 0.0, []
    for r in range(len(values) + 1):
        for combo in itertools.combinations(range(len(values)), r):
            w = sum(weights[i] for i in combo)
            v = sum(values[i] for i in combo)
            if w <= cap and v > best + 1e-12:
                best, best_set = v, list(combo)
    return best, best_set


def test_knapsack_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = rng.integers(1, 9)
        values = rng.random(n).round(3).tolist()
        weights = rng.integers(1, 20, n).tolist()
        cap = int(rng.integers(1, 60))
        chosen = knapsack(values, weights, cap)
        assert sum(weights[i] for i in chosen) <= cap
        assert abs(sum(values[i] for i in chosen) - brute_force(values, weights, cap)[0]) < 1e-9


def test_f_score_known_values():
    m = np.array([1, 1, 0, 0])
    u = np.array([0, 1, 1, 0])
    p, r, f = f_score(m, u)
    assert (p, r) == (0.5, 0.5) and abs(f - 0.5) < 1e-12
    assert f_score(np.zeros(4), u) == (0.0, 0.0, 0.0)


def test_evaluate_summary_max_vs_mean():
    machine = np.array([1, 1, 0, 0])
    users = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
    assert evaluate_summary(machine, users, "max") == 100.0
    assert evaluate_summary(machine, users, "mean") == 50.0


def test_upsample_and_budget(video):
    scores = np.random.default_rng(1).random(video.n_steps)
    fs = upsample_scores(scores, video.picks, video.n_frames)
    assert fs.shape == (video.n_frames,) and fs[video.picks[3]] == scores[3]
    summary = scores_to_summary(scores, video.change_points, video.n_frame_per_seg, video.n_frames, video.picks, 0.15)
    assert summary.sum() <= np.floor(0.15 * video.n_frames)
    assert set(np.unique(summary)) <= {0.0, 1.0}


def test_keyframes_select_their_shots(video):
    # one key frame inside shot 5 -> shot 5 is the only positive shot -> it is selected
    kf = [video.n_steps // 2 + 1]
    summary = scores_to_summary(keyframes_to_scores(kf, video.n_steps), video.change_points, video.n_frame_per_seg, video.n_frames, video.picks)
    s, e = video.change_points[5]
    assert summary[s : e + 1].all() and summary.sum() == e - s + 1
    assert evaluate_summary(summary, video.user_summary, "max") == 100.0


def test_rank_correlation():
    gt = np.arange(10, dtype=float)
    tau, rho = rank_correlation(gt.copy(), gt)
    assert abs(tau - 1) < 1e-12 and abs(rho - 1) < 1e-12
    assert np.isnan(rank_correlation(np.ones(10), gt)[0])
