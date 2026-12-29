"""Exact 0/1 knapsack, the same routine as src/evaluation/summe_protocol.py in the research code."""

from __future__ import annotations

import numpy as np


def knapsack(values, weights, capacity: int) -> list[int]:
    """Return the indices (ascending) of the items that maximise total value within ``capacity``."""
    n = len(values)
    if n != len(weights):
        raise ValueError("values and weights differ in length")
    capacity = int(capacity)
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
