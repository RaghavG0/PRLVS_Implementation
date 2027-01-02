"""Video summarisation environment (paper §3.1, Eq. 15)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..models.encoders import Observation
from ..models.lookahead import tau_l_steps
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
        f_score_fn=None,
        r_v_mode: str = "unsupervised",
    ) -> None:
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.N = int(self.features.shape[0])
        if self.N < K + 1:
            raise ValueError(f"video has {self.N} frames, needs more than K={K}")
        self.K = K
        self.tau_l = tau_l_steps(tau_l, self.N)
        self.tau_s = int(tau_s)
        self.r_vr_mode = r_vr_mode
        self.r_h_mode = r_h_mode
        self.include_video = include_video
        self.r_v_mode = r_v_mode
        self.f_score_fn = f_score_fn  # PRLVS-s: sorted key frames -> F-score in [0, 1] against the ground truth
        if r_h_mode == "f_score" and f_score_fn is None:
            raise ValueError("r_h_mode='f_score' needs f_score_fn")
        self.selected = np.zeros(K, dtype=np.int64)
        self.info_prev = 0.0

    @property
    def deltas(self) -> dict[int, int]:
        return {LEFT_MARKEDLY: -self.tau_l, RIGHT_MARKEDLY: self.tau_l, LEFT_MARGINALLY: -self.tau_s, RIGHT_MARGINALLY: self.tau_s}

    def reset(self, rng: np.random.Generator) -> Observation:
        """Random initial summary (paper §3.2)."""
        self.selected = np.sort(rng.choice(self.N, size=self.K, replace=False))
        if self.r_h_mode == "f_score":
            self.info_prev = float(self.f_score_fn(self.selected))
        else:
            self.info_prev = information(torch.full((self.K,), 1.0 / self.K), self.r_h_mode)
        return self.observation()

    def observation(self) -> Observation:
        idx = torch.as_tensor(self.selected)
        return Observation(
            feats=self.features[idx].unsqueeze(0),
            positions=idx.float().unsqueeze(0),
            video=self.features.unsqueeze(0) if self.include_video else None,
        )

    def valid_moves(self, a_h: int) -> np.ndarray:
        """(4,) bool: which vertical moves of frame ``a_h`` keep the key frames strictly ordered (Eq. 15)."""
        out = np.zeros(4, dtype=bool)
        for a_v, d in self.deltas.items():
            new = int(np.clip(self.selected[a_h] + d, 0, self.N - 1))
            lo = self.selected[a_h - 1] if a_h > 0 else -1
            hi = self.selected[a_h + 1] if a_h < self.K - 1 else self.N
            out[a_v] = lo < new < hi
        return out

    def step(self, a_h: int, a_v: int, h_probs: torch.Tensor) -> StepResult:
        if not 0 <= a_h < self.K or not 0 <= a_v < 4:
            raise ValueError(f"invalid action ({a_h}, {a_v})")
        supervised = self.r_h_mode == "f_score"
        if not supervised:
            r_h, self.info_prev = horizontal_reward(h_probs, self.info_prev, self.r_h_mode)
        old = int(self.selected[a_h])
        new = int(np.clip(old + self.deltas[a_v], 0, self.N - 1))
        candidate = self.selected.copy()
        candidate[a_h] = new
        if np.any(np.diff(candidate) <= 0):  # Eq. 15 keep-order (duplicates also invalid)
            return StepResult(0.0, 0.0 if supervised else r_h, True, old, old)
        self.selected = candidate
        if supervised:  # PRLVS-s: r_h = F_t - F_{t-1}
            f_now = float(self.f_score_fn(self.selected))
            r_h, self.info_prev = f_now - self.info_prev, f_now
        if supervised and self.r_v_mode == "f_score":  # our extension: same progressive F reward for pi_v
            return StepResult(r_h, r_h, False, old, new)
        idx = torch.as_tensor(self.selected)
        r_v = vertical_reward(self.features[idx], self.selected, self.features, self.r_vr_mode)
        return StepResult(r_v, r_h, False, old, new)
