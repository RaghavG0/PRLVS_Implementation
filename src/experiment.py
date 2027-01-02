"""Train and evaluate one (configuration, fold, seed) run and write a JSON record."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import platform
import time
from pathlib import Path

import numpy as np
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
    """Train on the fold's training videos for ``cfg.epochs`` epochs, then evaluate once on the fold's test videos.

    With ``cfg.val_videos > 0`` that many training videos are held out (fixed per fold), the model is scored on them
    every ``cfg.val_every`` epochs, and the best-validation model is the one reported; the last-epoch model is
    evaluated too and stored under ``final_epoch``. Test videos are never used for any choice."""
    set_seed(seed)
    videos = load_videos(cfg.h5_path)
    keys = list(videos)
    split = load_splits(cfg.split_path)[fold]
    train_keys = list(split["train_keys"])
    val_keys: list[str] = []
    if cfg.val_videos > 0:
        val_keys = sorted(np.random.default_rng(1000 + fold).choice(train_keys, cfg.val_videos, replace=False).tolist(), key=keys.index)
        train_keys = [k for k in train_keys if k not in set(val_keys)]
    train = [videos[k] for k in train_keys if videos[k].n_steps > cfg.K]
    extra_keys: list[str] = []
    for path in cfg.extra_train_h5:
        tag = Path(path).stem.replace("eccv16_dataset_", "").split("_google")[0]
        for k, v in load_videos(path).items():
            if v.n_steps > cfg.K:
                train.append(dataclasses.replace(v, key=f"{tag}/{k}"))
                extra_keys.append(f"{tag}/{k}")
    test_keys = split["test_keys"]

    trainer = PRLVSTrainer(cfg, seed)

    def val_score() -> float:
        def sel(video, init_seed):
            return trainer.summarise(video, init_seed)[1]
        return evaluate_keyframe_model(sel, [videos[k] for k in val_keys], [keys.index(k) for k in val_keys],
                                       cfg.eval_inits, cfg.summary_proportion, "max")["f_score"]

    best = {"f": -1.0, "epoch": 0, "state": None}
    val_curve = []
    history = []
    t0 = time.time()
    pretrain = None
    if cfg.pretrain_importance_updates > 0:
        losses = trainer.pretrain_importance(train, cfg.pretrain_importance_updates)
        pretrain = {"updates": len(losses), "first_100_loss": float(np.mean(losses[:100])), "last_100_loss": float(np.mean(losses[-100:]))}
        log.info("%s fold=%d pretrained importance: loss %.4f -> %.4f", cfg.name, fold, pretrain["first_100_loss"], pretrain["last_100_loss"])
        if val_keys:  # epoch 0 = the importance-guided policy before any RL; it can be the selected model
            f_val = val_score()
            val_curve.append((0, f_val))
            best = {"f": f_val, "epoch": 0,
                    "state": (copy.deepcopy(trainer.h_policy.state_dict()), copy.deepcopy(trainer.v_policy.state_dict()))}
    for epoch in range(cfg.epochs):
        stats = trainer.train_epoch(train)
        stats["epoch"] = epoch + 1
        if val_keys and ((epoch + 1) % cfg.val_every == 0 or epoch + 1 == cfg.epochs):
            f_val = val_score()
            stats["val_f"] = f_val
            val_curve.append((epoch + 1, f_val))
            if f_val > best["f"]:
                best = {"f": f_val, "epoch": epoch + 1,
                        "state": (copy.deepcopy(trainer.h_policy.state_dict()), copy.deepcopy(trainer.v_policy.state_dict()))}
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

    def test_eval():
        steps.clear()
        res = evaluate_keyframe_model(
            select, [videos[k] for k in test_keys], [keys.index(k) for k in test_keys], cfg.eval_inits, cfg.summary_proportion, "max"
        )
        for v in res["videos"]:
            for r in v["runs"]:
                r["inference_steps"] = steps[(v["key"], r["init_seed"])]
        return res

    result = test_eval()
    selection = {"mode": "last_epoch"}
    if val_keys:
        final_epoch = {k: result[k] for k in ("f_score", "kendall_tau", "spearman_rho")}
        trainer.h_policy.load_state_dict(best["state"][0])
        trainer.v_policy.load_state_dict(best["state"][1])
        trainer.save(ckpt_path.with_name(ckpt_path.stem + "_bestval.pt"), fold=fold, seed=seed, epoch=best["epoch"])
        result = test_eval()
        selection = {"mode": "best_validation", "val_keys": val_keys, "best_epoch": best["epoch"], "best_val_f": best["f"],
                     "val_curve": val_curve, "final_epoch": final_epoch}

    record = {
        "config": cfg.to_dict(),
        "fold": fold,
        "seed": seed,
        "train_keys": train_keys,
        "extra_train_keys": extra_keys,
        "model_selection": selection,
        "importance_pretraining": pretrain,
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
