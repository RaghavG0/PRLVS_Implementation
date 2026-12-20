"""Video summarisation environment (paper §3.1, Eq. 15)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..models.encoders import Observation
from .rewards import horizontal_reward, information, vertical_reward

LEFT_MARKEDLY, RIGHT_MARKEDLY, LEFT_MARGINALLY, RIGHT_MARGINALLY = range(4)


@dataclass
class StepResult:
    r_v: float
    r_h: float
    done: bool
    moved_from: int
    moved_to: int


class VideoSumEnv:
    """State: the K selected frames (sub-sampled indices, strictly increasing).

    One step = horizontal action a_h (anchor) + vertical action a_v (move).
    If the move breaks temporal order (Eq. 15) the episode terminates, the
    move is discarded and r_v = 0.
    """

    def __init__(
        self,
        features: np.ndarray,
        K: int = 10,
        tau_l: str | int = "n_over_50",
        tau_s: int = 1,
        r_vr_mode: str = "drdsn",
        r_h_mode: str = "log",
        include_video: bool = False,
    ) -> None:
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.N = int(self.features.shape[0])
        if self.N < K + 1:
            raise ValueError(f"video has {self.N} frames, needs more than K={K}")
        self.K = K
        self.tau_l = max(1, self.N // 50) if tau_l == "n_over_50" else int(tau_l)
        self.tau_s = int(tau_s)
        self.r_vr_mode = r_vr_mode
        self.r_h_mode = r_h_mode
        self.include_video = include_video
        self.selected = np.zeros(K, dtype=np.int64)
        self.info_prev = 0.0

    @property
    def deltas(self) -> dict[int, int]:
        return {LEFT_MARKEDLY: -self.tau_l, RIGHT_MARKEDLY: self.tau_l, LEFT_MARGINALLY: -self.tau_s, RIGHT_MARGINALLY: self.tau_s}

    def reset(self, rng: np.random.Generator) -> Observation:
        """Random initial summary (paper §3.2)."""
        self.selected = np.sort(rng.choice(self.N, size=self.K, replace=False))
        self.info_prev = information(torch.full((self.K,), 1.0 / self.K), self.r_h_mode)
        return self.observation()

    def observation(self) -> Observation:
        idx = torch.as_tensor(self.selected)
        return Observation(
            feats=self.features[idx].unsqueeze(0),
            positions=idx.float().unsqueeze(0),
            video=self.features.unsqueeze(0) if self.include_video else None,
        )

    def step(self, a_h: int, a_v: int, h_probs: torch.Tensor) -> StepResult:
        if not 0 <= a_h < self.K or not 0 <= a_v < 4:
            raise ValueError(f"invalid action ({a_h}, {a_v})")
        r_h, self.info_prev = horizontal_reward(h_probs, self.info_prev, self.r_h_mode)
        old = int(self.selected[a_h])
        new = int(np.clip(old + self.deltas[a_v], 0, self.N - 1))
        candidate = self.selected.copy()
        candidate[a_h] = new
        if np.any(np.diff(candidate) <= 0):  # Eq. 15 keep-order (duplicates also invalid)
            return StepResult(0.0, r_h, True, old, old)
        self.selected = candidate
        idx = torch.as_tensor(self.selected)
        r_v = vertical_reward(self.features[idx], self.selected, self.features, self.r_vr_mode)
        return StepResult(r_v, r_h, False, old, new)
