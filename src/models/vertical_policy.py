"""Vertical policy pi_v(a_v | s_t, a_h) and critic V_v(s_t, a_h) (paper Eq. 2, 10, 12)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import Observation

N_VERTICAL_ACTIONS = 4  # left markedly, right markedly, left marginally, right marginally


class VerticalPolicy(nn.Module):
    """Chooses how to move the anchor. Conditioned on a_h by reading the anchor's encoder state."""

    def __init__(self, encoder: nn.Module, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.actor = nn.Linear(hidden_dim, N_VERTICAL_ACTIONS)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, obs: Observation, a_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """a_h: (B,) long. Returns logits (B, 4) and value (B,)."""
        tokens, _ = self.encoder(obs)
        anchor = tokens[torch.arange(tokens.shape[0], device=tokens.device), a_h]  # (B, H)
        return self.actor(anchor), self.critic(anchor).squeeze(-1)
