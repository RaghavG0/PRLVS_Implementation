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
    # Augmented setting (paper Table 5, following [8]): every video in these files is added to the TRAINING set of
    # every fold. Never used for validation or test. Empty = canonical setting (only the fold's own training videos).
    extra_train_h5: list = field(default_factory=list)

    # model (paper §4.3)
    encoder: str = "lstm"  # lstm | self_attention | cross_attention
    feat_dim: int = 1024
    hidden_dim: int = 256
    attn_heads: int = 4  # extension only
    attn_ffn_dim: int = 512  # extension only
    lookahead: bool = False  # extension only: policies see the candidate frames of each move (src/models/lookahead.py)

    # environment (paper §3.1, §4.3)
    K: int = 10
    tau_l: str = "n_over_50"  # "n_over_50" (§3.1) or an integer string such as "5" (§4.3); "n_over_<d>" = our variants
    tau_s: int = 1
    T: int = 50  # unspecified in paper
    # Our change (not the paper): False = Eq. 15, an order-breaking move ends the episode. True = such moves are
    # masked out of the vertical policy, so every episode (training and test) runs T steps.
    mask_invalid: bool = False
    # Our extension: weight of an auxiliary loss that teaches the lookahead candidate encoders to predict each
    # training frame's human importance (h5 gtscore, min-max scaled per video). 0 = off. Needs lookahead.
    aux_importance: float = 0.0
    # Importance-guided PRLVS (our extension, needs aux_importance > 0): before RL, the candidate encoders' importance
    # heads are pre-trained for this many updates (one training video each, lr 1e-3, MSE to scaled gtscore), and the
    # policies' logits get + beta * predicted importance gain, beta initialised to guided_beta. 0 = off.
    pretrain_importance_updates: int = 0
    guided_beta: float = 0.0

    # rewards (paper §3.2)
    r_vr_mode: str = "drdsn"  # drdsn | literal  (Eq. 4 is ambiguous)
    r_h_mode: str = "log"  # log | literal | f_score   (Eq. 7 literal is ~1e-10; f_score = PRLVS-s, Table 4)
    # PRLVS-s (paper §4.4.3): "replace the unsupervised reward r_h with a supervised reward which calculates the
    # F-score between generated summary and the ground truth". r_h_t = F_t - F_{t-1} (progressive, like Eq. 7).
    f_reward_reduce: str = "max"  # F against annotators: max (SumMe protocol) | mean
    # What the supervised reward measures. "f_score" = paper's PRLVS-s. "gtscore" = our denser variant: the mean human
    # importance score (h5 gtscore) of the K selected frames, so every move that lands on a better frame is rewarded.
    sup_signal: str = "f_score"
    # Our extension of PRLVS-s (NOT in the paper): the vertical policy also gets r_v_t = F_t - F_{t-1}
    # instead of Eq. 3-5. "unsupervised" = paper.
    r_v_mode: str = "unsupervised"

    # model selection (not in paper): hold out this many training videos per fold as validation, evaluate every
    # val_every epochs, keep the best-validation checkpoint. 0 = last epoch only (main study).
    val_videos: int = 0
    val_every: int = 10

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
        if self.tau_l.startswith("n_over_") and int(self.tau_l[7:]) > 0:
            return self.tau_l
        return int(self.tau_l)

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
    if cfg.aux_importance > 0 and not cfg.lookahead:
        raise ValueError("aux_importance needs lookahead: true")
    if (cfg.guided_beta > 0 or cfg.pretrain_importance_updates > 0) and cfg.aux_importance <= 0:
        raise ValueError("guided_beta / pretrain_importance_updates need aux_importance > 0")
    if cfg.encoder not in {"lstm", "self_attention", "cross_attention"}:
        raise ValueError(f"encoder must be lstm|self_attention|cross_attention, got {cfg.encoder}")
    if cfg.r_vr_mode not in {"drdsn", "literal"}:
        raise ValueError(f"r_vr_mode must be drdsn|literal, got {cfg.r_vr_mode}")
    if cfg.r_h_mode not in {"log", "literal", "f_score"}:
        raise ValueError(f"r_h_mode must be log|literal|f_score, got {cfg.r_h_mode}")
    if cfg.r_v_mode not in {"unsupervised", "f_score"}:
        raise ValueError("r_v_mode must be unsupervised|f_score")
    if cfg.r_v_mode == "f_score" and cfg.r_h_mode != "f_score":
        raise ValueError("r_v_mode=f_score requires r_h_mode=f_score")
    if cfg.sup_signal not in {"f_score", "gtscore"}:
        raise ValueError("sup_signal must be f_score|gtscore")
    if cfg.f_reward_reduce not in {"max", "mean"}:
        raise ValueError("f_reward_reduce must be max|mean")
    if cfg.K < 2:
        raise ValueError("K must be >= 2")
    if cfg.hidden_dim % cfg.attn_heads != 0:
        raise ValueError("hidden_dim must be divisible by attn_heads")
    cfg.tau_l_value  # raises if not an int or "n_over_50"
