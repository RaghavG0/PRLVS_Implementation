"""Temporal attention blocks used by the PRLVS extensions.

These modules are NOT part of the original PRLVS paper. They are used only by
the ``self_attention`` and ``cross_attention`` encoder configurations.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_encoding(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal encoding of (possibly non-contiguous) frame positions.

    Args:
        positions: (B, L) float tensor of sub-sampled frame indices g(j).
        dim: even embedding size.

    Returns:
        (B, L, dim) tensor. Uses the actual frame index rather than the token
        index, so the encoding reflects how far apart the selected frames are.
    """
    if dim % 2:
        raise ValueError("dim must be even")
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=positions.device, dtype=torch.float32) / half)
    angles = positions.float().unsqueeze(-1) * freqs  # (B, L, half)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class AttentionBlock(nn.Module):
    """Pre-LayerNorm transformer block: x + MHA(LN(x), LN(ctx)) then x + FFN(LN(x)).

    ``cross=False``: self-attention over ``x``. ``cross=True``: ``x`` (queries)
    attends to ``context`` (keys/values), which has its own LayerNorm.
    """

    def __init__(self, dim: int, heads: int, ffn_dim: int, cross: bool = False) -> None:
        super().__init__()
        self.cross = cross
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim) if cross else None
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))
        self.last_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        if (context is not None) != self.cross:
            raise ValueError("context must be given iff the block was built with cross=True")
        q = self.norm_q(x)
        kv = q if context is None else self.norm_kv(context)
        out, weights = self.attn(q, kv, kv, need_weights=True, average_attn_weights=True)
        self.last_weights = weights.detach()  # (B, Lq, Lk), rows sum to 1
        x = x + out
        return x + self.ffn(self.norm_ffn(x))
