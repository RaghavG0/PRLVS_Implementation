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
    """Pre-LayerNorm transformer block with explicit multi-head scaled dot-product attention.

        x = x + W_o · concat_h softmax(Q_h K_hᵀ / sqrt(d_h)) V_h
        x = x + FFN(LN(x))

    ``cross=False``: Q, K, V all come from LN(x) (self-attention over the K selected frames).
    ``cross=True``: Q from LN(x), K and V from LN(context) (selected frames attend to the video).
    The context may have batch size 1 and is broadcast over the query batch, so the T states of
    one episode share a single key/value computation for the video.
    """

    def __init__(self, dim: int, heads: int, ffn_dim: int, cross: bool = False) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.cross, self.heads, self.d_head = cross, heads, dim // heads
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim) if cross else None
        self.w_q, self.w_k, self.w_v, self.w_o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))
        self.last_weights: torch.Tensor | None = None  # (B, Lq, Lk), averaged over heads
        self._kv_cache: tuple | None = None

    def _split(self, t: torch.Tensor) -> torch.Tensor:  # (B, L, dim) -> (B, heads, L, d_head)
        return t.view(t.shape[0], t.shape[1], self.heads, self.d_head).transpose(1, 2)

    def _keys_values(self, kv_in_src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kv_in = self.norm_kv(kv_in_src)
        return self._split(self.w_k(kv_in)), self._split(self.w_v(kv_in))

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        if (context is not None) != self.cross:
            raise ValueError("context must be given iff the block was built with cross=True")
        q_in = self.norm_q(x)
        if context is None:
            k, v = self._split(self.w_k(q_in)), self._split(self.w_v(q_in))
        elif torch.is_grad_enabled():
            k, v = self._keys_values(context)
        else:  # rollout: the same video context is reused at every step until parameters change
            key = (id(context), *(p._version for p in (self.norm_kv.weight, self.w_k.weight, self.w_v.weight)))
            if self._kv_cache is None or self._kv_cache[0] != key:
                self._kv_cache = (key, *self._keys_values(context), context)
            k, v = self._kv_cache[1], self._kv_cache[2]
        q = self._split(self.w_q(q_in))
        weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.d_head), dim=-1)  # (B, h, Lq, Lk)
        self.last_weights = weights.mean(1).detach()
        out = (weights @ v).transpose(1, 2).reshape(x.shape)
        x = x + self.w_o(out)
        return x + self.ffn(self.norm_ffn(x))
