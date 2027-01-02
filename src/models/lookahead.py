"""Lookahead heads: our extension, NOT in the PRLVS paper.

The paper describes the agent as "checking if [the key frames'] adjacent frames are better than them", but its state
is only the K selected frames, so neither policy can see the frames a move would land on. These heads add exactly
that information: the features of the four candidate frames each action would move to (±tau_l, ±tau_s).

* Vertical: one logit per candidate, from [anchor state, proj(candidate), proj(candidate) - proj(anchor)].
* Horizontal: each selected frame's logit also sees the best of its four candidate embeddings.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def candidate_positions(positions: torch.Tensor, n: int, tau_l: int | str, tau_s: int) -> torch.Tensor:
    """(B, K) sub-sampled positions -> (B, K, 4) candidate positions in the environment's action order
    (left markedly, right markedly, left marginally, right marginally), clipped to the video."""
    tl = max(1, n // 50) if tau_l == "n_over_50" else int(tau_l)
    deltas = torch.tensor([-tl, tl, -tau_s, tau_s], device=positions.device)
    return (positions.long().unsqueeze(-1) + deltas).clamp(0, n - 1)


class CandidateEncoder(nn.Module):
    def __init__(self, feat_dim: int, hidden_dim: int, tau_l: int | str, tau_s: int) -> None:
        super().__init__()
        self.proj = nn.Linear(feat_dim, hidden_dim)
        self.tau_l, self.tau_s = tau_l, tau_s

    def forward(self, feats: torch.Tensor, positions: torch.Tensor, video: torch.Tensor):
        """Returns proj(selected) (B, K, H) and proj(candidates) (B, K, 4, H)."""
        if video is None:
            raise ValueError("lookahead needs obs.video")
        n = video.shape[1]
        cand = video[0][candidate_positions(positions, n, self.tau_l, self.tau_s)]  # (B, K, 4, D)
        return self.proj(feats), self.proj(cand)


class LookaheadVerticalHead(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, anchor_state: torch.Tensor, anchor_emb: torch.Tensor, cand_emb: torch.Tensor) -> torch.Tensor:
        """anchor_state, anchor_emb: (B, H); cand_emb: (B, 4, H) -> logits (B, 4)."""
        a = anchor_state.unsqueeze(1).expand_as(cand_emb)
        x = torch.cat([a, cand_emb, cand_emb - anchor_emb.unsqueeze(1)], dim=-1)
        return self.score(x).squeeze(-1)


class LookaheadHorizontalHead(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, tokens: torch.Tensor, sel_emb: torch.Tensor, cand_emb: torch.Tensor) -> torch.Tensor:
        """tokens, sel_emb: (B, K, H); cand_emb: (B, K, 4, H) -> logits (B, K)."""
        best = cand_emb.max(dim=2).values
        return self.score(torch.cat([tokens, best, best - sel_emb], dim=-1)).squeeze(-1)
