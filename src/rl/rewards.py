"""PRLVS rewards (paper §3.2, Eq. 3-7), vectorised.

Interpretation choices for ambiguous equations are selected by config and
explained in docs/methodology.md.
"""

from __future__ import annotations

import numpy as np
import torch


def diversity_reward(sel_feats: torch.Tensor, positions: np.ndarray, near: int = 2) -> float:
    """Eq. 3: mean pairwise (1 - cosine) over the K selected frames.

    Paper rule: a pair's term is set to 1 when |g(i) - g(j)| > ``near``.
    """
    k = sel_feats.shape[0]
    if k < 2:
        return 0.0
    x = torch.nn.functional.normalize(sel_feats, dim=1)
    dissim = 1.0 - x @ x.T
    pos = torch.as_tensor(np.asarray(positions), dtype=torch.long)
    far = (pos[:, None] - pos[None, :]).abs() > near
    dissim = torch.where(far, torch.ones_like(dissim), dissim)
    off_diag = ~torch.eye(k, dtype=torch.bool)
    return float(dissim[off_diag].mean())


def representativeness_reward(sel_feats: torch.Tensor, video_feats: torch.Tensor, mode: str = "drdsn") -> float:
    """Eq. 4.

    ``drdsn`` (default): selected frames are cluster centres for every frame of
    the video, ``exp(-mean_t min_j ||x_t - x_sel_j||)`` as in Zhou et al. [10].
    ``literal``: nearest *other* selected frame, ``exp(-mean_i min_{j!=i} ||x_i - x_j||)``
    (the original repository's reading; rewards redundant selections).
    """
    if mode == "drdsn":
        dist = torch.cdist(video_feats, sel_feats)  # (N, K)
        return float(torch.exp(-dist.min(dim=1).values.mean()))
    if mode == "literal":
        dist = torch.cdist(sel_feats, sel_feats)
        dist.fill_diagonal_(float("inf"))
        return float(torch.exp(-dist.min(dim=1).values.mean()))
    raise ValueError(f"unknown r_vr mode {mode}")


def vertical_reward(sel_feats, positions, video_feats, r_vr_mode: str = "drdsn") -> float:
    """Eq. 5: r_v = 0.5 r_vd + 0.5 r_vr."""
    return 0.5 * diversity_reward(sel_feats, positions) + 0.5 * representativeness_reward(sel_feats, video_feats, r_vr_mode)


def information(probs: torch.Tensor, mode: str = "log") -> float:
    """Eq. 6: I_t = prod_i p(a_h = i | s_t); ``log`` returns log I_t."""
    probs = probs.detach().reshape(-1).double()
    if mode == "log":
        return float(torch.log(probs.clamp_min(1e-12)).sum())
    if mode == "literal":
        return float(torch.prod(probs))
    raise ValueError(f"unknown r_h mode {mode}")


def horizontal_reward(probs_t: torch.Tensor, info_prev: float, mode: str = "log") -> tuple[float, float]:
    """Eq. 7: r_h = I_t - I_{t-1}. Returns (r_h, I_t)."""
    info_t = information(probs_t, mode)
    return info_t - info_prev, info_t
