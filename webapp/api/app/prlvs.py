"""PRLVS inference in NumPy (baseline LSTM policies, greedy actions).

Mirrors src/rl/rollout.py::greedy_summary and src/rl/environment.py from the research code:
start from K random sorted frames drawn with ``np.random.default_rng(seed)``, then for up to T steps the
horizontal policy picks the anchor (argmax), the vertical policy picks a move (argmax) among
{-tau_l, +tau_l, -1, +1} with tau_l = max(1, N // 50); a move that breaks temporal order ends the episode and
is discarded. tests/test_prlvs_equivalence.py checks this against the PyTorch implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class LSTMHead:
    w_ih: np.ndarray  # (4H, D)
    w_hh: np.ndarray  # (4H, H)
    bias: np.ndarray  # (4H,)  b_ih + b_hh
    actor_w: np.ndarray
    actor_b: np.ndarray

    def tokens(self, x: np.ndarray) -> np.ndarray:
        """x (K, D) -> per-step hidden states (K, H). Gate order i, f, g, o as in torch.nn.LSTM."""
        H = self.w_hh.shape[1]
        h = np.zeros(H, dtype=np.float32)
        c = np.zeros(H, dtype=np.float32)
        pre = x @ self.w_ih.T + self.bias  # input part for all steps at once
        out = np.empty((len(x), H), dtype=np.float32)
        for t in range(len(x)):
            g = pre[t] + self.w_hh @ h
            i, f = _sigmoid(g[:H]), _sigmoid(g[H : 2 * H])
            gg, o = np.tanh(g[2 * H : 3 * H]), _sigmoid(g[3 * H :])
            c = f * c + i * gg
            h = o * np.tanh(c)
            out[t] = h
        return out


class PRLVSModel:
    def __init__(self, weights_path: str, K: int = 10, T: int = 50) -> None:
        z = np.load(weights_path)
        self.meta = {k[5:]: z[k].item() for k in z.files if k.startswith("meta.")}
        self.K, self.T = K, T

        def head(p: str) -> LSTMHead:
            return LSTMHead(
                z[f"{p}.w_ih"].astype(np.float32),
                z[f"{p}.w_hh"].astype(np.float32),
                z[f"{p}.bias"].astype(np.float32),
                z[f"{p}.actor_w"].astype(np.float32),
                z[f"{p}.actor_b"].astype(np.float32),
            )

        self.h, self.v = head("h_policy"), head("v_policy")

    def summarise(self, features: np.ndarray, seed: int = 0) -> dict:
        """features (N, 1024) at 2 fps. Returns initial and final key frames and the steps taken."""
        N = len(features)
        if N <= self.K:
            raise ValueError(f"need more than {self.K} sampled frames, got {N}")
        feats = np.asarray(features, dtype=np.float32)
        tau_l = max(1, N // 50)
        deltas = (-tau_l, tau_l, -1, 1)
        sel = np.sort(np.random.default_rng(seed).choice(N, size=self.K, replace=False))
        initial = sel.copy()
        steps = 0
        for _ in range(self.T):
            x = feats[sel]
            a_h = int(np.argmax(self.h.tokens(x) @ self.h.actor_w[0] + self.h.actor_b[0]))
            anchor = self.v.tokens(x)[a_h]
            a_v = int(np.argmax(self.v.actor_w @ anchor + self.v.actor_b))
            steps += 1
            cand = sel.copy()
            cand[a_h] = int(np.clip(sel[a_h] + deltas[a_v], 0, N - 1))
            if np.any(np.diff(cand) <= 0):
                break
            sel = cand
        return {"initial": initial.tolist(), "final": sel.tolist(), "steps": steps, "tau_l": tau_l}
