"""Standard keyshot evaluation for SumMe/TVSum.

This follows the protocol used by the methods PRLVS compares against
(Zhang et al. [8], Rochan et al. [19], Zhou et al. [10]):

1. sub-sampled frame scores are expanded to the original frame rate via ``picks``;
2. each KTS shot gets the mean score of its frames;
3. shots are chosen by 0/1 knapsack with capacity floor(proportion * n_frames);
4. F-score (Eq. 16-17) is computed against every annotator's ``user_summary``
   and reduced with ``max`` (SumMe) or ``mean`` (TVSum).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def knapsack(values: list[float], weights: list[int], capacity: int) -> list[int]:
    """Exact 0/1 knapsack (dynamic programming). Returns chosen item indices in ascending order."""
    n = len(values)
    if n != len(weights):
        raise ValueError("values and weights differ in length")
    dp = np.zeros((n + 1, capacity + 1))
    take = np.zeros((n + 1, capacity + 1), dtype=bool)
    for i in range(1, n + 1):
        w, v = int(weights[i - 1]), float(values[i - 1])
        dp[i] = dp[i - 1]
        if 0 < w <= capacity:
            cand = dp[i - 1, : capacity + 1 - w] + v
            better = cand > dp[i, w:]
            dp[i, w:][better] = cand[better]
            take[i, w:][better] = True
    chosen, c = [], capacity
    for i in range(n, 0, -1):
        if take[i, c]:
            chosen.append(i - 1)
            c -= int(weights[i - 1])
    return sorted(chosen)


def upsample_scores(scores: np.ndarray, picks: np.ndarray, n_frames: int) -> np.ndarray:
    """Each sub-sampled score covers frames [picks[i], picks[i+1])."""
    if len(scores) != len(picks):
        raise ValueError("scores and picks differ in length")
    frame_scores = np.zeros(n_frames, dtype=np.float64)
    bounds = np.append(picks, n_frames)
    for i in range(len(picks)):
        frame_scores[bounds[i] : bounds[i + 1]] = scores[i]
    return frame_scores


def scores_to_summary(scores, change_points, n_frame_per_seg, n_frames, picks, proportion=0.15) -> np.ndarray:
    """Sub-sampled scores -> binary keyshot summary at the original frame rate."""
    frame_scores = upsample_scores(np.asarray(scores, dtype=np.float64), picks, n_frames)
    shot_scores = [float(frame_scores[s : e + 1].mean()) for s, e in change_points]
    chosen = knapsack(shot_scores, [int(w) for w in n_frame_per_seg], int(np.floor(n_frames * proportion)))
    summary = np.zeros(n_frames, dtype=np.float32)
    for i in chosen:
        s, e = change_points[i]
        summary[s : e + 1] = 1.0
    return summary


def keyframes_to_scores(keyframes: np.ndarray, n_steps: int) -> np.ndarray:
    """PRLVS outputs K key frames; score 1 at key frames, 0 elsewhere (engineering decision, see docs)."""
    scores = np.zeros(n_steps, dtype=np.float32)
    scores[np.asarray(keyframes, dtype=np.int64)] = 1.0
    return scores


def f_score(machine: np.ndarray, user: np.ndarray) -> tuple[float, float, float]:
    """Eq. 16-17. Returns (precision, recall, F) in [0, 1]."""
    n = min(len(machine), len(user))
    m, u = machine[:n] > 0, user[:n] > 0
    overlap = float(np.logical_and(m, u).sum())
    if overlap == 0:
        return 0.0, 0.0, 0.0
    p, r = overlap / m.sum(), overlap / u.sum()
    return p, r, 2 * p * r / (p + r)


def evaluate_summary(machine: np.ndarray, user_summary: np.ndarray, reduce: str = "max") -> float:
    """F-score (percent) against all annotators, reduced by ``max`` (SumMe) or ``mean`` (TVSum)."""
    fs = [f_score(machine, u)[2] for u in user_summary]
    if reduce == "max":
        return 100.0 * max(fs)
    if reduce == "mean":
        return 100.0 * float(np.mean(fs))
    raise ValueError(reduce)


def rank_correlation(scores: np.ndarray, gtscore: np.ndarray) -> tuple[float, float]:
    """Kendall tau-b and Spearman rho between predicted and mean human scores (sub-sampled frames).

    Returns NaN when the prediction is constant.
    """
    if np.all(scores == scores[0]):
        return float("nan"), float("nan")
    return float(stats.kendalltau(scores, gtscore)[0]), float(stats.spearmanr(scores, gtscore)[0])
