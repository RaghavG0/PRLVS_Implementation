"""Train and evaluate one (configuration, fold, seed) run and write a JSON record."""

from __future__ import annotations

import json
import logging
import platform
import time
from pathlib import Path

import torch

from .config import Config
from .data.dataset import load_videos
from .data.splits import load_splits
from .evaluation.evaluate import evaluate_keyframe_model
from .rl.trainer import PRLVSTrainer
from .utils.seed import git_commit, set_seed

log = logging.getLogger(__name__)


def run_fold(
    cfg: Config,
    fold: int,
    seed: int,
    results_dir: str | Path = "experiments/results",
    checkpoint_dir: str | Path = "checkpoints",
    log_every: int = 10,
) -> dict:
    """Train on the fold's training videos for ``cfg.epochs`` epochs, then evaluate the
    final model once on the fold's test videos. No test-set model selection."""
    set_seed(seed)
    videos = load_videos(cfg.h5_path)
    keys = list(videos)
    split = load_splits(cfg.split_path)[fold]
    train = [videos[k] for k in split["train_keys"] if videos[k].n_steps > cfg.K]
    test_keys = split["test_keys"]

    trainer = PRLVSTrainer(cfg, seed)
    history = []
    t0 = time.time()
    for epoch in range(cfg.epochs):
        stats = trainer.train_epoch(train)
        stats["epoch"] = epoch + 1
        history.append(stats)
        if (epoch + 1) % log_every == 0 or epoch == 0:
            log.info(
                "%s fold=%d seed=%d epoch=%d loss=%.4f r_v=%.4f r_h=%.5f len=%.1f",
                cfg.name, fold, seed, epoch + 1, stats["loss"], stats["mean_r_v"], stats["mean_r_h"], stats["episode_len"],
            )
    train_seconds = time.time() - t0

    ckpt_path = Path(checkpoint_dir) / cfg.name / f"seed{seed}_fold{fold}.pt"
    trainer.save(ckpt_path, fold=fold, seed=seed, epochs=cfg.epochs)

    steps: dict[tuple[str, int], int] = {}

    def select(video, init_seed):
        _, final, n = trainer.summarise(video, init_seed)
        steps[(video.key, init_seed)] = n
        return final

    result = evaluate_keyframe_model(
        select, [videos[k] for k in test_keys], [keys.index(k) for k in test_keys], cfg.eval_inits, cfg.summary_proportion, "max"
    )
    for v in result["videos"]:
        for r in v["runs"]:
            r["inference_steps"] = steps[(v["key"], r["init_seed"])]

    record = {
        "config": cfg.to_dict(),
        "fold": fold,
        "seed": seed,
        "train_keys": split["train_keys"],
        "test_keys": test_keys,
        "train_seconds": train_seconds,
        "n_parameters": sum(p.numel() for p in list(trainer.h_policy.parameters()) + list(trainer.v_policy.parameters())),
        "checkpoint": str(ckpt_path),
        "git_commit": git_commit(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "history": history,
        **result,
    }
    out = Path(results_dir) / cfg.name / f"seed{seed}" / f"fold{fold}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    log.info("%s fold=%d seed=%d F=%.2f tau=%.3f rho=%.3f train=%.0fs -> %s",
             cfg.name, fold, seed, result["f_score"], result["kendall_tau"], result["spearman_rho"], train_seconds, out)
    return record
