"""Builds the pair of PRLVS actor-critics from a config."""

from __future__ import annotations

from ..config import Config
from .encoders import build_encoder
from .horizontal_policy import HorizontalPolicy
from .lookahead import CandidateEncoder, LookaheadHorizontalHead, LookaheadVerticalHead
from .vertical_policy import VerticalPolicy


def build_policies(cfg: Config) -> tuple[HorizontalPolicy, VerticalPolicy]:
    """Two independent actor-critics with their own encoders (paper: "separate" policies, §3.2)."""

    def enc():
        return build_encoder(cfg.encoder, cfg.feat_dim, cfg.hidden_dim, cfg.attn_heads, cfg.attn_ffn_dim)

    if not cfg.lookahead:
        return HorizontalPolicy(enc(), cfg.hidden_dim), VerticalPolicy(enc(), cfg.hidden_dim)
    h_look = (CandidateEncoder(cfg.feat_dim, cfg.hidden_dim, cfg.tau_l_value, cfg.tau_s, cfg.aux_importance > 0, cfg.guided_beta), LookaheadHorizontalHead(cfg.hidden_dim))
    v_look = (CandidateEncoder(cfg.feat_dim, cfg.hidden_dim, cfg.tau_l_value, cfg.tau_s, cfg.aux_importance > 0, cfg.guided_beta), LookaheadVerticalHead(cfg.hidden_dim))
    return HorizontalPolicy(enc(), cfg.hidden_dim, h_look), VerticalPolicy(enc(), cfg.hidden_dim, v_look)
