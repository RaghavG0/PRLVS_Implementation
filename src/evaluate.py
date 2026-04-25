"""
Evaluation for PRLVS
Computes frame-level F-score.
"""

import torch
import numpy as np


def compute_fscore(summary: np.ndarray, gtsummary: np.ndarray) -> float:
    """
    Eq. (16)(17) from paper.

    P = |A ∩ B| / |A|
    R = |A ∩ B| / |B|
    F = 2PR / (P+R)
    """

    A = summary.astype(bool)
    B = gtsummary.astype(bool)

    inter = np.logical_and(A, B).sum()

    precision = inter / (A.sum() + 1e-8)
    recall = inter / (B.sum() + 1e-8)

    if precision + recall < 1e-8:
        return 0.0

    return 100.0 * (2 * precision * recall) / (precision + recall)


def indices_to_binary_summary(indices: np.ndarray, n_frames: int) -> np.ndarray:
    """
    Convert selected frame indices -> binary summary vector.
    """

    summary = np.zeros(n_frames, dtype=np.float32)
    summary[indices] = 1.0
    return summary


def evaluate_fscore(trainer, dataset, K: int = 10) -> float:
    """
    Evaluate average F-score over dataset.
    """

    trainer.h_policy.eval()
    trainer.v_policy.eval()

    fscores = []

    with torch.no_grad():
        for sample in dataset:
            features = sample["features"].numpy()
            gtsummary = sample["gtsummary"].numpy()

            N = len(features)

            if N < K + 1:
                continue

            selected = trainer.get_summary_indices(features)

            summary = indices_to_binary_summary(
                selected,
                N,
            )

            fs = compute_fscore(
                summary,
                gtsummary,
            )

            fscores.append(fs)

    trainer.h_policy.train()
    trainer.v_policy.train()

    return float(np.mean(fscores)) if fscores else 0.0