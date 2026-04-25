"""
Final PRLVS Trainer (paper-aligned)
"""

from dataclasses import dataclass
from typing import List
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from .environment import VideoSumEnv
from .policies import HorizontalPolicy, VerticalPolicy


@dataclass
class TrajectoryStep:
    log_prob_h: torch.Tensor
    value_h: torch.Tensor
    reward_h: float

    log_prob_v: torch.Tensor
    value_v: torch.Tensor
    reward_v: float

    done: bool


class PRLVSTrainer:
    def __init__(
        self,
        feat_dim=1024,
        hidden_dim=256,
        K=10,
        lr=1e-5,
        weight_decay=1e-5,
        gamma=0.99,
        T=50,
        Ec=10,
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.K = K
        self.gamma = gamma
        self.T = T
        self.Ec = Ec
        self.device = device

        self.iteration = 0
        self.mode = "horizontal"

        self.h_policy = HorizontalPolicy(
            input_dim=feat_dim,
            hidden_dim=hidden_dim,
        ).to(device)

        self.v_policy = VerticalPolicy(
            input_dim=feat_dim,
            hidden_dim=hidden_dim,
        ).to(device)

        self.optimizer = optim.Adam(
            list(self.h_policy.parameters()) +
            list(self.v_policy.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )


    def _apply_freeze(self, mode):
        if mode == "horizontal":
            for p in self.h_policy.parameters():
                p.requires_grad = True
            for p in self.v_policy.parameters():
                p.requires_grad = False
        else:
            for p in self.h_policy.parameters():
                p.requires_grad = False
            for p in self.v_policy.parameters():
                p.requires_grad = True

    def _maybe_switch(self):
        if self.iteration > 0 and self.iteration % self.Ec == 0:
            self.mode = (
                "vertical"
                if self.mode == "horizontal"
                else "horizontal"
            )

        # apply current mode freeze
        self._apply_freeze(self.mode)

    def _discounted_returns(self, rewards, bootstrap=0.0):
        R = bootstrap
        returns = []

        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)

        return torch.tensor(
            returns,
            dtype=torch.float32,
            device=self.device,
        )

    def run_episode(self, env: VideoSumEnv):
        state = env.reset().to(self.device)

        trajectory = []
        done = False
        last_a_h = 0

        for _ in range(self.T):
            # horizontal
            a_h, log_prob_h, value_h, h_probs = \
                self.h_policy.get_action(state)

            last_a_h = a_h

            # vertical
            a_v, log_prob_v, value_v, _ = \
                self.v_policy.get_action(state, a_h)

            # transition
            next_state, r_v, r_h, done, _ = env.step(
                a_h,
                a_v,
                h_probs.detach(),
            )

            next_state = next_state.to(self.device)

            trajectory.append(
                TrajectoryStep(
                    log_prob_h=log_prob_h,
                    value_h=value_h,
                    reward_h=float(r_h),

                    log_prob_v=log_prob_v,
                    value_v=value_v,
                    reward_v=float(r_v),

                    done=done,
                )
            )

            state = next_state

            if done:
                break

        return trajectory, state, last_a_h, done

    def update(self, trajectory, terminal_state, last_a_h, done):
        if len(trajectory) == 0:
            return {"loss": 0.0}

        # switch BEFORE update
        self._maybe_switch()

        rewards_h = [step.reward_h for step in trajectory]
        rewards_v = [step.reward_v for step in trajectory]

        # ===== bootstrap fix =====
        if done:
            bootstrap_h = 0.0
            bootstrap_v = 0.0
        else:
            with torch.no_grad():
                _, terminal_value_h = self.h_policy(terminal_state)
                _, terminal_value_v = self.v_policy(
                    terminal_state,
                    last_a_h,
                )

            bootstrap_h = terminal_value_h.item()
            bootstrap_v = terminal_value_v.item()

        returns_h = self._discounted_returns(
            rewards_h,
            bootstrap=bootstrap_h,
        )

        returns_v = self._discounted_returns(
            rewards_v,
            bootstrap=bootstrap_v,
        )
        # =========================

        log_probs_h = torch.stack(
            [step.log_prob_h for step in trajectory]
        )

        values_h = torch.stack(
            [step.value_h for step in trajectory]
        ).reshape(-1)

        log_probs_v = torch.stack(
            [step.log_prob_v for step in trajectory]
        )

        values_v = torch.stack(
            [step.value_v for step in trajectory]
        ).reshape(-1)

        adv_h = returns_h - values_h.detach()
        adv_v = returns_v - values_v.detach()

        actor_h = -(log_probs_h * adv_h).mean()
        critic_h = F.mse_loss(values_h, returns_h)

        actor_v = -(log_probs_v * adv_v).mean()
        critic_v = F.mse_loss(values_v, returns_v)

        if self.mode == "horizontal":
            loss = actor_h + critic_h
        else:
            loss = actor_v + critic_v

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            list(self.h_policy.parameters()) +
            list(self.v_policy.parameters()),
            1.0,
        )

        self.optimizer.step()

        for p in self.h_policy.parameters():
            p.requires_grad = True

        for p in self.v_policy.parameters():
            p.requires_grad = True

        info = {
            "loss": float(loss.item()),
            "mode": self.mode,
            "avg_r_h": float(np.mean(rewards_h)),
            "avg_r_v": float(np.mean(rewards_v)),
            "episode_len": len(trajectory),
        }

        self.iteration += 1

        return info

    def train_epoch(self, dataset, epoch):
        self.h_policy.train()
        self.v_policy.train()

        losses = []
        rv_list = []
        rh_list = []

        for sample in dataset:
            features = sample["features"].cpu().numpy()

            if len(features) < self.K + 1:
                continue

            env = VideoSumEnv(features, K=self.K)

            trajectory, terminal_state, last_a_h, done = \
                self.run_episode(env)

            if len(trajectory) == 0:
                continue

            info = self.update(
                trajectory,
                terminal_state,
                last_a_h,
                done,
            )

            losses.append(info["loss"])
            rv_list.append(info["avg_r_v"])
            rh_list.append(info["avg_r_h"])

        return {
            "avg_loss": float(np.mean(losses)) if losses else 0.0,
            "avg_r_v": float(np.mean(rv_list)) if rv_list else 0.0,
            "avg_r_h": float(np.mean(rh_list)) if rh_list else 0.0,
            "mode": self.mode,
        }

    @torch.no_grad()
    def get_summary_indices(self, features):
        self.h_policy.eval()
        self.v_policy.eval()

        env = VideoSumEnv(features, K=self.K)

        state = env.reset().to(self.device)

        for _ in range(self.T):
            h_probs, _ = self.h_policy(state)
            a_h = torch.argmax(h_probs).item()

            v_probs, _ = self.v_policy(state, a_h)
            a_v = torch.argmax(v_probs).item()

            next_state, _, _, done, _ = env.step(
                a_h,
                a_v,
                h_probs.squeeze(0),
            )

            state = next_state.to(self.device)

            if done:
                break

        return env.get_summary_frames()