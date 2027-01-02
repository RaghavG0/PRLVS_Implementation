"""A2C training of the two PRLVS policies (Algorithm 1, Eq. 8-14)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import Config
from ..data.dataset import Video
from ..models.actor_critic import build_policies
from ..evaluation.summe_protocol import evaluate_summary, keyframes_to_scores, scores_to_summary
from .environment import VideoSumEnv
from .rollout import Trajectory, evaluate_actions, greedy_summary, rollout

log = logging.getLogger(__name__)


def discounted_returns(rewards: list[float], gamma: float, bootstrap: float) -> torch.Tensor:
    """Eq. 8: R_t = r_t + gamma R_{t+1}, with R_{T+1} = bootstrap (0 if terminated)."""
    out, running = [], bootstrap
    for r in reversed(rewards):
        running = r + gamma * running
        out.append(running)
    return torch.tensor(out[::-1], dtype=torch.float32)


def a2c_losses(log_probs: torch.Tensor, values: torch.Tensor, returns: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eq. 9-12 for one trajectory (B = 1): actor = -mean(log pi * A), critic = mean((R - V)^2)."""
    advantage = returns - values.detach()
    return -(log_probs * advantage).mean(), F.mse_loss(values, returns)


class PRLVSTrainer:
    def __init__(self, cfg: Config, seed: int) -> None:
        self.cfg = cfg
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.h_policy, self.v_policy = build_policies(cfg)
        self.optimizer = torch.optim.Adam(
            list(self.h_policy.parameters()) + list(self.v_policy.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.updates = 0  # j in Algorithm 1

    # Algorithm 1, lines 5-8: switch every E_c updates; the horizontal policy trains first.
    def active_policy(self, update_index: int | None = None) -> str:
        j = self.updates if update_index is None else update_index
        return "horizontal" if (j // self.cfg.E_c) % 2 == 0 else "vertical"

    def _f_score_fn(self, video: Video):
        if self.cfg.sup_signal == "gtscore":
            gt = np.asarray(video.gtscore, dtype=np.float64)
            return lambda selected: float(gt[np.asarray(selected)].mean())

        def f(selected):
            summary = scores_to_summary(keyframes_to_scores(selected, video.n_steps), video.change_points,
                                        video.n_frame_per_seg, video.n_frames, video.picks, self.cfg.summary_proportion)
            return evaluate_summary(summary, video.user_summary, self.cfg.f_reward_reduce) / 100.0
        return f

    def make_env(self, video: Video, training: bool = True) -> VideoSumEnv:
        # The ground-truth reward is only ever built for training videos (summarise() passes training=False).
        supervised = self.cfg.r_h_mode == "f_score" and training
        return VideoSumEnv(
            video.features,
            K=self.cfg.K,
            tau_l=self.cfg.tau_l_value,
            tau_s=self.cfg.tau_s,
            r_vr_mode=self.cfg.r_vr_mode,
            r_h_mode=self.cfg.r_h_mode if (training or self.cfg.r_h_mode != "f_score") else "log",
            include_video=self.cfg.encoder == "cross_attention" or self.cfg.lookahead,
            f_score_fn=self._f_score_fn(video) if supervised else None,
            r_v_mode=self.cfg.r_v_mode if supervised else "unsupervised",
        )

    def _bootstrap(self, traj: Trajectory, active: str) -> float:
        if traj.done or traj.final_obs is None:
            return 0.0
        with torch.no_grad():
            h_logits, h_value = self.h_policy(traj.final_obs)
            if active == "horizontal":
                return float(h_value)
            _, v_value = self.v_policy(traj.final_obs, h_logits.argmax(dim=-1))
            return float(v_value)

    def train_step(self, video: Video) -> dict[str, float]:
        """One episode + one optimiser update of the active policy (freeze = no gradient to the other)."""
        active = self.active_policy()
        self.h_policy.train()
        self.v_policy.train()
        traj = rollout(self.make_env(video), self.h_policy, self.v_policy, self.cfg.T, self.rng, self.cfg.mask_invalid)
        rewards = traj.r_h if active == "horizontal" else traj.r_v
        returns = discounted_returns(rewards, self.cfg.gamma, self._bootstrap(traj, active))
        log_probs, values = evaluate_actions(traj, self.h_policy, self.v_policy, active)
        actor, critic = a2c_losses(log_probs, values, returns)
        loss = actor + critic  # Eq. 14 under the Algorithm-1 reading of lambda
        aux = torch.zeros(())
        if self.cfg.aux_importance > 0:  # our extension: supervised importance loss on the active policy's encoder
            pol = self.h_policy if active == "horizontal" else self.v_policy
            gt = np.asarray(video.gtscore, dtype=np.float32)
            target = torch.from_numpy((gt - gt.min()) / (gt.max() - gt.min() + 1e-8))
            aux = F.mse_loss(pol.cand_enc.importance(torch.from_numpy(video.features)), target)
            loss = loss + self.cfg.aux_importance * aux
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        params = list((self.h_policy if active == "horizontal" else self.v_policy).parameters())
        if self.cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip)
        self.optimizer.step()  # Adam skips parameters whose .grad is None (the frozen policy)
        self.updates += 1
        return {
            "active": 0.0 if active == "horizontal" else 1.0,
            "loss": float(loss.detach()),
            "actor_loss": float(actor.detach()),
            "critic_loss": float(critic.detach()),
            "aux_loss": float(aux.detach()),
            "mean_r_h": float(np.mean(traj.r_h)),
            "mean_r_v": float(np.mean(traj.r_v)),
            "episode_len": float(len(traj)),
        }

    def pretrain_importance(self, videos: list[Video], updates: int, lr: float = 1e-3) -> list[float]:
        """Supervised pre-training of both candidate encoders' importance heads on training videos (our extension)."""
        encs = [self.h_policy.cand_enc, self.v_policy.cand_enc]
        params = [p for e in encs for n, p in e.named_parameters() if n != "beta"]
        opt = torch.optim.Adam(params, lr=lr, weight_decay=self.cfg.weight_decay)
        losses = []
        for i in range(updates):
            video = videos[int(self.rng.integers(len(videos)))]
            gt = np.asarray(video.gtscore, dtype=np.float32)
            target = torch.from_numpy((gt - gt.min()) / (gt.max() - gt.min() + 1e-8))
            x = torch.from_numpy(video.features)
            loss = sum(F.mse_loss(e.importance(x), target) for e in encs) / len(encs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        return losses

    def train_epoch(self, videos: list[Video]) -> dict[str, float]:
        order = self.rng.permutation(len(videos))
        stats = [self.train_step(videos[i]) for i in order]
        return {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}

    def summarise(self, video: Video, init_seed: int) -> tuple[np.ndarray, np.ndarray, int]:
        """Greedy key-frame selection from a fixed initial summary (seeded by ``init_seed``)."""
        self.h_policy.eval()
        self.v_policy.eval()
        return greedy_summary(self.make_env(video, training=False), self.h_policy, self.v_policy, self.cfg.T, np.random.default_rng(init_seed),
                              self.cfg.mask_invalid)

    # ---- checkpoints -------------------------------------------------------
    def save(self, path: str | Path, **meta) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.cfg.to_dict(),
                "h_policy": self.h_policy.state_dict(),
                "v_policy": self.v_policy.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "updates": self.updates,
                "rng_state": self.rng.bit_generator.state,
                "meta": meta,
            },
            path,
        )

    def load(self, path: str | Path) -> dict:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt["config"]["encoder"] != self.cfg.encoder:
            raise ValueError(f"checkpoint encoder {ckpt['config']['encoder']} != config encoder {self.cfg.encoder}")
        self.h_policy.load_state_dict(ckpt["h_policy"])
        self.v_policy.load_state_dict(ckpt["v_policy"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.updates = ckpt["updates"]
        self.rng.bit_generator.state = ckpt["rng_state"]
        return ckpt.get("meta", {})
