"""
ORIGINAL (PAPER-ACCURATE) — v2 corrected.

Key fix: Both a_h and a_v are always executed. The "freeze" in Algorithm 1
refers to gradient freezing during the loss computation phase, NOT action skipping.

When training horizontal: full step (a_h + a_v) runs, but only r_h / L_h is computed.
When training vertical:   full step (a_h + a_v) runs, and both r_h, r_v, L_v computed.
"""
import numpy as np
import math
import torch
import torch.nn.functional as F
from .rewards import compute_rv, compute_rh

class VideoSumEnv:
    """
    PRLVS Environment — corrected v2.
    Both a_h and a_v execute every step.
    """
    ACTION_LEFT_MARKEDLY   = 0
    ACTION_RIGHT_MARKEDLY  = 1
    ACTION_LEFT_MARGINALLY = 2
    ACTION_RIGHT_MARGINALLY = 3

    def __init__(self, features: np.ndarray, K: int = 10):
        self.features = torch.FloatTensor(features)  # (N, 1024)
        self.N = features.shape[0]
        self.K = K
        self.tau_l = max(1, self.N // 50)   # markedly: N/50 steps
        self.tau_s = 1                        # marginally: 1 step
        self.selected_indices = None
        self.prev_h_probs = None
        self.t = 0
        self.fps_used = 2.0                   # will be set by pipeline

    def reset(self) -> torch.Tensor:
        self.selected_indices = np.sort(
            np.random.choice(self.N, size=self.K, replace=False)
        )
        self.t = 0
        self.prev_h_probs = torch.ones(self.K) / self.K
        return self._get_state()

    def step(self, a_h: int, a_v: int, h_probs: torch.Tensor):
        assert 0 <= a_h < self.K
        assert 0 <= a_v < 4

        old_pos = int(self.selected_indices[a_h])

        # horizontal reward
        r_h = compute_rh(h_probs, self.prev_h_probs)
        self.prev_h_probs = h_probs.detach().clone()

        # vertical move
        delta = self._get_delta(a_v)

        new_pos = int(
            np.clip(old_pos + delta, 0, self.N - 1)
        )

        candidate_indices = self.selected_indices.copy()
        candidate_indices[a_h] = new_pos

        info = {
            "selected_indices": self.selected_indices.copy(),
            "anchor": int(a_h),
            "moved_from": old_pos,
            "moved_to": int(new_pos),
            "delta": int(delta),
        }

        # terminate BEFORE reward
        done = self._check_order_violated(candidate_indices)

        if done:
            self.t += 1
            return self._get_state(), 0.0, r_h, True, info

        # commit valid move
        self.selected_indices = candidate_indices

        next_state = self._get_state()

        r_v = compute_rv(
            next_state,
            self.selected_indices,
        )

        self.t += 1

        return next_state, r_v, r_h, False, info


    def _get_state(self) -> torch.Tensor:
        return self.features[self.selected_indices]

    def _get_delta(self, a_v: int) -> int:
        return {0: -self.tau_l, 1: +self.tau_l,
                2: -self.tau_s, 3: +self.tau_s}[a_v]

    def _check_order_violated(self, indices: np.ndarray) -> bool:
        for j in range(len(indices) - 1):
            if indices[j] >= indices[j + 1]:
                return True
        return False

    def get_summary_frames(self) -> np.ndarray:
        return self.selected_indices.copy()

    def frames_to_timestamps(self, fps: float) -> list:
        """Convert frame indices to timestamps in seconds."""
        return [int(idx) / fps for idx in self.selected_indices]