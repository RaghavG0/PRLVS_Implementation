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
    """Per-step quantities for the policy being trained (the other is run without gradients)."""

    log_probs: list[torch.Tensor] = field(default_factory=list)
    values: list[torch.Tensor] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    r_h: list[float] = field(default_factory=list)
    r_v: list[float] = field(default_factory=list)
    done: bool = False
    final_obs: Observation | None = None

    def __len__(self) -> int:
        return len(self.rewards)


def rollout(
    env: VideoSumEnv,
    h_policy: HorizontalPolicy,
    v_policy: VerticalPolicy,
    active: str,
    T: int,
    rng: np.random.Generator,
) -> Trajectory:
    """Sample one episode. Both a_h and a_v are executed at every step (see docs/methodology.md).

    Gradients are tracked only for the ``active`` policy ("horizontal" or "vertical").
    """
    if active not in {"horizontal", "vertical"}:
        raise ValueError(active)
    traj = Trajectory()
    obs = env.reset(rng)
    for _ in range(T):
        with torch.set_grad_enabled(active == "horizontal"):
            h_logits, h_value = h_policy(obs)
            h_dist = Categorical(logits=h_logits)
            a_h = h_dist.sample()
        with torch.set_grad_enabled(active == "vertical"):
            v_logits, v_value = v_policy(obs, a_h)
            v_dist = Categorical(logits=v_logits)
            a_v = v_dist.sample()
        res = env.step(int(a_h), int(a_v), torch.softmax(h_logits.detach(), dim=-1))
        if active == "horizontal":
            traj.log_probs.append(h_dist.log_prob(a_h).squeeze(0))
            traj.values.append(h_value.squeeze(0))
            traj.rewards.append(res.r_h)
        else:
            traj.log_probs.append(v_dist.log_prob(a_v).squeeze(0))
            traj.values.append(v_value.squeeze(0))
            traj.rewards.append(res.r_v)
        traj.r_h.append(res.r_h)
        traj.r_v.append(res.r_v)
        obs = env.observation()
        if res.done:
            traj.done = True
            break
    traj.final_obs = obs
    return traj


@torch.no_grad()
def greedy_summary(
    env: VideoSumEnv,
    h_policy: HorizontalPolicy,
    v_policy: VerticalPolicy,
    T: int,
    rng: np.random.Generator,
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
        res = env.step(int(a_h), int(v_logits.argmax(dim=-1)), torch.softmax(h_logits, dim=-1))
        steps += 1
        if res.done:
            break
        obs = env.observation()
    return initial, env.selected.copy(), steps
