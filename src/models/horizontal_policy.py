"""Horizontal policy pi_h(a_h | s_t) and critic V_h(s_t) (paper Eq. 1, 9, 11)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import Observation


class HorizontalPolicy(nn.Module):
    """Chooses the anchor: one of the K selected frames.

    Actor: one logit per selected frame from its encoder state -> softmax over K.
    Critic: linear head on the encoder's summary vector.
    """

    def __init__(self, encoder: nn.Module, hidden_dim: int, lookahead: nn.Module | None = None) -> None:
        super().__init__()
        self.encoder = encoder
        self.actor = nn.Linear(hidden_dim, 1)
        self.critic = nn.Linear(hidden_dim, 1)
        self.lookahead = lookahead  # (CandidateEncoder, LookaheadHorizontalHead) or None (paper)
        if lookahead is not None:
            self.cand_enc, self.look_head = lookahead

    def forward(self, obs: Observation) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns logits (B, K) and value (B,)."""
        tokens, summary = self.encoder(obs)
        if self.lookahead is not None:
            sel_emb, cand_emb = self.cand_enc(obs.feats, obs.positions, obs.video)
            return self.look_head(tokens, sel_emb, cand_emb), self.critic(summary).squeeze(-1)
        return self.actor(tokens).squeeze(-1), self.critic(summary).squeeze(-1)
