"""State encoders. Each maps an observation to per-frame states and a summary vector.

Observation tensors (batch size B is always 1 in PRLVS training, paper §4.3):
    feats:      (B, K, D)  features of the K selected frames, temporal order
    positions:  (B, K)     their sub-sampled frame indices g(j)
    video:      (B, N, D)  all frame features (cross-attention only)

Output:
    tokens:  (B, K, H)  per-selected-frame hidden states
    summary: (B, H)     final LSTM hidden state
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .temporal_attention import AttentionBlock, sinusoidal_encoding


@dataclass
class Observation:
    feats: torch.Tensor
    positions: torch.Tensor
    video: torch.Tensor | None = None


class LSTMEncoder(nn.Module):
    """Paper baseline: single-layer LSTM over the K selected frame features (hidden 256, §4.3)."""

    def __init__(self, feat_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden_dim, batch_first=True)

    def forward(self, obs: Observation) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, (h_n, _) = self.lstm(obs.feats)
        return tokens, h_n[-1]


class SelfAttentionEncoder(nn.Module):
    """Extension A: Linear(D->H) + position encoding -> self-attention block over K frames -> LSTM."""

    def __init__(self, feat_dim: int, hidden_dim: int, heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.proj = nn.Linear(feat_dim, hidden_dim)
        self.block = AttentionBlock(hidden_dim, heads, ffn_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, obs: Observation) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.proj(obs.feats) + sinusoidal_encoding(obs.positions, self.hidden_dim)
        x = self.block(x)
        tokens, (h_n, _) = self.lstm(x)
        return tokens, h_n[-1]


class CrossAttentionEncoder(nn.Module):
    """Extension B: selected frames (queries) attend to every frame of the video, then LSTM."""

    def __init__(self, feat_dim: int, hidden_dim: int, heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.proj = nn.Linear(feat_dim, hidden_dim)  # shared by queries and keys/values
        self.block = AttentionBlock(hidden_dim, heads, ffn_dim, cross=True)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, obs: Observation) -> tuple[torch.Tensor, torch.Tensor]:
        if obs.video is None:
            raise ValueError("CrossAttentionEncoder needs obs.video")
        n = obs.video.shape[1]
        video_pos = torch.arange(n, device=obs.video.device, dtype=torch.float32).unsqueeze(0)
        q = self.proj(obs.feats) + sinusoidal_encoding(obs.positions, self.hidden_dim)
        ctx = self.proj(obs.video) + sinusoidal_encoding(video_pos, self.hidden_dim)
        x = self.block(q, ctx)
        tokens, (h_n, _) = self.lstm(x)
        return tokens, h_n[-1]


def build_encoder(kind: str, feat_dim: int, hidden_dim: int, heads: int = 4, ffn_dim: int = 512) -> nn.Module:
    if kind == "lstm":
        return LSTMEncoder(feat_dim, hidden_dim)
    if kind == "self_attention":
        return SelfAttentionEncoder(feat_dim, hidden_dim, heads, ffn_dim)
    if kind == "cross_attention":
        return CrossAttentionEncoder(feat_dim, hidden_dim, heads, ffn_dim)
    raise ValueError(f"unknown encoder {kind}")
