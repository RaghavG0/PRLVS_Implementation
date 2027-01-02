"""Episode rollout for one video (Algorithm 1, lines 10-18)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.distributions import Categorical

from ..models.encoders import Observation
from ..models.horizontal_policy import HorizontalPolicy
from ..models.vertical_policy import VerticalPolicy
from .environment import VideoSumEnv


@dataclass
class Trajectory:
    """One episode. Actions are sampled without gradients; the active policy's log-probs and
    values are recomputed in one batched forward pass at update time (``evaluate_actions``).
    The parameters do not change between rollout and update, so this equals tracking
    gradients step by step, at a fraction of the cost."""

    feats: list[torch.Tensor] = field(default_factory=list)  # each (1, K, D)
    positions: list[torch.Tensor] = field(default_factory=list)  # each (1, K)
    video: torch.Tensor | None = None  # (1, N, D), cross-attention only
    a_h: list[int] = field(default_factory=list)
    a_v: list[int] = field(default_factory=list)
    r_h: list[float] = field(default_factory=list)
    r_v: list[float] = field(default_factory=list)
    v_masks: list[torch.Tensor] = field(default_factory=list)  # each (1, 4) bool; only with mask_invalid
    done: bool = False
    final_obs: Observation | None = None

    def __len__(self) -> int:
        return len(self.a_h)

    def batched_observation(self) -> Observation:
        return Observation(torch.cat(self.feats), torch.cat(self.positions), self.video)


@torch.no_grad()
def rollout(
    env: VideoSumEnv,
    h_policy: HorizontalPolicy,
    v_policy: VerticalPolicy,
    T: int,
    rng: np.random.Generator,
    mask_invalid: bool = False,
) -> Trajectory:
    """Sample one episode with both policies. Both a_h and a_v are executed at every step
    (see docs/methodology.md). With ``mask_invalid`` (our change, not the paper) the vertical policy can only pick
    moves that keep the frames ordered, so the episode runs T steps instead of ending at the first crossing."""
    traj = Trajectory()
    obs = env.reset(rng)
    traj.video = obs.video
    for _ in range(T):
        h_logits, _ = h_policy(obs)
        a_h = Categorical(logits=h_logits).sample()
        v_logits, _ = v_policy(obs, a_h)
        if mask_invalid:
            mask = torch.as_tensor(env.valid_moves(int(a_h))).unsqueeze(0)
            if not mask.any():
                mask = torch.ones_like(mask)
            traj.v_masks.append(mask)
            v_logits = v_logits.masked_fill(~mask, float("-inf"))
        a_v = Categorical(logits=v_logits).sample()
        res = env.step(int(a_h), int(a_v), torch.softmax(h_logits, dim=-1))
        traj.feats.append(obs.feats)
        traj.positions.append(obs.positions)
        traj.a_h.append(int(a_h))
        traj.a_v.append(int(a_v))
        traj.r_h.append(res.r_h)
        traj.r_v.append(res.r_v)
        obs = env.observation()
        if res.done:
            traj.done = True
            break
    traj.final_obs = obs
    return traj


def evaluate_actions(traj: Trajectory, h_policy: HorizontalPolicy, v_policy: VerticalPolicy, active: str):
    """Batched (T-step) log-probs and values of the active policy, with gradients."""
    obs = traj.batched_observation()
    a_h = torch.tensor(traj.a_h)
    if active == "horizontal":
        logits, values = h_policy(obs)
        return Categorical(logits=logits).log_prob(a_h), values
    if active == "vertical":
        logits, values = v_policy(obs, a_h)
        if traj.v_masks:
            logits = logits.masked_fill(~torch.cat(traj.v_masks), float("-inf"))
        return Categorical(logits=logits).log_prob(torch.tensor(traj.a_v)), values
    raise ValueError(active)


@torch.no_grad()
def greedy_summary(
    env: VideoSumEnv,
    h_policy: HorizontalPolicy,
    v_policy: VerticalPolicy,
    T: int,
    rng: np.random.Generator,
    mask_invalid: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Deterministic inference: argmax actions from a seeded initial summary.

    Returns (initial key frames, final key frames, steps taken).
    """
    obs = env.reset(rng)
    initial = env.selected.copy()
    steps = 0
    for _ in range(T):
        h_logits, _ = h_policy(obs)
        a_h = h_logits.argmax(dim=-1)
        v_logits, _ = v_policy(obs, a_h)
        if mask_invalid:
            mask = torch.as_tensor(env.valid_moves(int(a_h))).unsqueeze(0)
            if mask.any():
                v_logits = v_logits.masked_fill(~mask, float("-inf"))
        res = env.step(int(a_h), int(v_logits.argmax(dim=-1)), torch.softmax(h_logits, dim=-1))
        steps += 1
        if res.done:
            break
        obs = env.observation()
    return initial, env.selected.copy(), steps
