"""Experiment configuration.

All settings live in one dataclass loaded from YAML (see ``configs/``). Values
that the paper does not specify are marked ``# unspecified in paper`` and are
documented in ``docs/methodology.md``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    name: str = "prlvs_baseline"

    # data
    dataset: str = "summe"
    h5_path: str = "data/eccv16_dataset_summe_google_pool5.h5"
    split_path: str = "splits/summe_5fold.json"

    # model (paper §4.3)
    encoder: str = "lstm"  # lstm | self_attention | cross_attention
    feat_dim: int = 1024
    hidden_dim: int = 256
    attn_heads: int = 4  # extension only
    attn_ffn_dim: int = 512  # extension only

    # environment (paper §3.1, §4.3)
    K: int = 10
    tau_l: str = "n_over_50"  # "n_over_50" (§3.1) or an integer string such as "5" (§4.3)
    tau_s: int = 1
    T: int = 50  # unspecified in paper

    # rewards (paper §3.2)
    r_vr_mode: str = "drdsn"  # drdsn | literal  (Eq. 4 is ambiguous)
    r_h_mode: str = "log"  # log | literal      (Eq. 7 literal is ~1e-10)

    # optimisation (paper §4.3, Algorithm 1)
    epochs: int = 300
    lr: float = 1e-5
    weight_decay: float = 1e-5
    gamma: float = 0.99  # unspecified in paper
    E_c: int = 10
    grad_clip: float = 1.0  # not in paper; 0 disables

    # evaluation
    summary_proportion: float = 0.15
    eval_inits: int = 5  # number of fixed initial summaries per test video

    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def tau_l_value(self) -> str | int:
        return self.tau_l if self.tau_l == "n_over_50" else int(self.tau_l)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path, **overrides: Any) -> Config:
    """Load a YAML file into :class:`Config`. Unknown keys raise ``KeyError``."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    known = {f.name for f in fields(Config)}
    unknown = set(raw) - known
    if unknown:
        raise KeyError(f"Unknown config keys in {path}: {sorted(unknown)}")
    if "tau_l" in raw:
        raw["tau_l"] = str(raw["tau_l"])
    # PyYAML reads "1e-4" (no dot) as a string; coerce numbers to the declared type.
    types = {f.name: f.type for f in fields(Config)}
    for key, value in raw.items():
        if types[key] in ("float", float) and isinstance(value, (str, int)):
            raw[key] = float(value)
        elif types[key] in ("int", int) and isinstance(value, str):
            raw[key] = int(value)
    cfg = Config(**raw)
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    if cfg.encoder not in {"lstm", "self_attention", "cross_attention"}:
        raise ValueError(f"encoder must be lstm|self_attention|cross_attention, got {cfg.encoder}")
    if cfg.r_vr_mode not in {"drdsn", "literal"}:
        raise ValueError(f"r_vr_mode must be drdsn|literal, got {cfg.r_vr_mode}")
    if cfg.r_h_mode not in {"log", "literal"}:
        raise ValueError(f"r_h_mode must be log|literal, got {cfg.r_h_mode}")
    if cfg.K < 2:
        raise ValueError("K must be >= 2")
    if cfg.hidden_dim % cfg.attn_heads != 0:
        raise ValueError("hidden_dim must be divisible by attn_heads")
    cfg.tau_l_value  # raises if not an int or "n_over_50"
