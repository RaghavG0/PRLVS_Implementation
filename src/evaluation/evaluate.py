"""Evaluate key-frame selectors on test videos with the standard protocol."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from ..data.dataset import Video
from .summe_protocol import evaluate_summary, keyframes_to_scores, rank_correlation, scores_to_summary

KeyframeFn = Callable[[Video, int], np.ndarray]  # (video, init_seed) -> key frame indices


def init_seeds(video_index: int, n_inits: int, base: int = 10_000) -> list[int]:
    """Fixed initial-summary seeds per test video; identical for every model configuration."""
    return [base + 100 * video_index + i for i in range(n_inits)]


def evaluate_scores(video: Video, scores: np.ndarray, proportion: float, reduce: str) -> dict[str, float]:
    summary = scores_to_summary(scores, video.change_points, video.n_frame_per_seg, video.n_frames, video.picks, proportion)
    tau, rho = rank_correlation(scores, video.gtscore)
    return {"f_score": evaluate_summary(summary, video.user_summary, reduce), "kendall_tau": tau, "spearman_rho": rho}


def evaluate_keyframe_model(
    select: KeyframeFn,
    videos: list[Video],
    video_indices: list[int],
    n_inits: int,
    proportion: float = 0.15,
    reduce: str = "max",
) -> dict:
    """Per-video metrics averaged over ``n_inits`` fixed initial summaries, plus the fold mean."""
    per_video = []
    t0 = time.time()
    for video, vidx in zip(videos, video_indices):
        runs = []
        for seed in init_seeds(vidx, n_inits):
            keyframes = np.sort(np.asarray(select(video, seed)))
            m = evaluate_scores(video, keyframes_to_scores(keyframes, video.n_steps), proportion, reduce)
            m["init_seed"] = seed
            m["keyframes"] = keyframes.tolist()
            runs.append(m)
        per_video.append(
            {
                "key": video.key,
                "name": video.name,
                "f_score": float(np.mean([r["f_score"] for r in runs])),
                "kendall_tau": float(np.nanmean([r["kendall_tau"] for r in runs])),
                "spearman_rho": float(np.nanmean([r["spearman_rho"] for r in runs])),
                "runs": runs,
            }
        )
    return {
        "f_score": float(np.mean([v["f_score"] for v in per_video])),
        "kendall_tau": float(np.nanmean([v["kendall_tau"] for v in per_video])),
        "spearman_rho": float(np.nanmean([v["spearman_rho"] for v in per_video])),
        "eval_seconds": time.time() - t0,
        "videos": per_video,
    }
