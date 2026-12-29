"""Kernel temporal segmentation (Potapov et al., ECCV 2014), written from the paper.

Linear kernel on L2-normalised frame features. Dynamic programming finds the change points that minimise the
total within-segment scatter for a given number of segments. The SumMe/TVSum benchmark files use about one
segment per 10 sampled frames, so the service asks for that many segments.
"""

from __future__ import annotations

import numpy as np


def _scatter_table(X: np.ndarray) -> np.ndarray:
    """C[i, j] = within-segment scatter of frames [i, j) under a linear kernel (inf where j <= i)."""
    n = len(X)
    K = X @ X.T
    diag = np.concatenate([[0.0], np.cumsum(np.diag(K))])
    S = np.zeros((n + 1, n + 1))
    S[1:, 1:] = K.cumsum(0).cumsum(1)
    i = np.arange(n + 1)[:, None]
    j = np.arange(n + 1)[None, :]
    length = (j - i).astype(float)
    block = S[j, j] - S[i, j] - S[j, i] + S[i, i]
    with np.errstate(divide="ignore", invalid="ignore"):
        C = (diag[j] - diag[i]) - block / length
    C[length <= 0] = np.inf
    return C


def segment(features: np.ndarray, n_segments: int) -> list[tuple[int, int]]:
    """Split ``features`` (n, d) into ``n_segments`` contiguous segments.

    Returns inclusive (start, end) step indices covering 0..n-1 in order.
    """
    X = np.asarray(features, dtype=np.float64)
    n = len(X)
    if n == 0:
        raise ValueError("no frames")
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    m_total = int(min(max(1, n_segments), n))
    C = _scatter_table(X)
    D = np.full((m_total + 1, n + 1), np.inf)
    P = np.zeros((m_total + 1, n + 1), dtype=int)
    D[0, 0] = 0.0
    for m in range(1, m_total + 1):
        for j in range(m, n + 1):
            vals = D[m - 1, :j] + C[:j, j]
            k = int(np.argmin(vals))
            P[m, j], D[m, j] = k, vals[k]
    bounds, j = [], n
    for m in range(m_total, 0, -1):
        i = P[m, j]
        bounds.append((int(i), int(j - 1)))
        j = i
    return bounds[::-1]


def default_segments(n_steps: int) -> int:
    """About one shot per 10 sampled frames (5 s at 2 fps), as in the benchmark files."""
    return max(1, int(round(n_steps / 10)))
