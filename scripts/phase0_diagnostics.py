"""Phase 0 diagnostics for the existing (unmodified) PRLVS code.

This script does NOT train a model to convergence and does NOT produce
benchmark results. It measures properties of the existing code that the
audit in docs/repository_audit.md relies on:

1. The repository's own F-score (frame-level, K key frames vs. `gtsummary`)
   for random key frames.
2. The standard SumMe protocol (KTS shots, 15% knapsack budget, max F-score
   over the human `user_summary` annotations) for
     a) uniformly random frame scores,
     b) K random key frames converted to shots.
3. The distribution of the vertical reward terms r_vd and r_vr for random
   K-frame summaries.
4. Wall-clock time of one training epoch of the existing trainer on CPU,
   episode lengths, and whether parameters change.

It imports the ORIGINAL modules, which were replaced in the refactor. Run it
against a checkout of the audited commit:

    git worktree add ../prlvs_pre_audit 968f6e1
    python scripts/phase0_diagnostics.py --legacy-root ../prlvs_pre_audit \
        --h5 data/eccv16_dataset_summe_google_pool5.h5
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--legacy-root", required=True)
sys.path.insert(0, str(Path(_ap.parse_known_args()[0].legacy_root).resolve()))

from src.dataset import VideoDataset  # noqa: E402
from src.evaluate import compute_fscore, evaluate_fscore, indices_to_binary_summary  # noqa: E402
from src.rewards import compute_diversity_reward, compute_representativeness_reward  # noqa: E402
from src.trainer import PRLVSTrainer  # noqa: E402


def knapsack(values: list[float], weights: list[int], capacity: int) -> list[int]:
    """0/1 knapsack, returns indices of chosen items."""
    n = len(values)
    dp = np.zeros((n + 1, capacity + 1))
    keep = np.zeros((n + 1, capacity + 1), dtype=bool)
    for i in range(1, n + 1):
        w, v = int(weights[i - 1]), values[i - 1]
        dp[i] = dp[i - 1]
        if w <= capacity:
            cand = dp[i - 1, : capacity + 1 - w] + v
            better = cand > dp[i, w:]
            dp[i, w:][better] = cand[better]
            keep[i, w:][better] = True
    chosen, c = [], capacity
    for i in range(n, 0, -1):
        if keep[i, c]:
            chosen.append(i - 1)
            c -= int(weights[i - 1])
    return chosen


def generate_summary(scores, change_points, n_frames, n_frame_per_seg, picks, proportion=0.15):
    """Sub-sampled scores -> full-rate binary summary (KTS shots + knapsack)."""
    frame_scores = np.zeros(n_frames)
    bounds = np.append(picks, n_frames)
    for i in range(len(bounds) - 1):
        frame_scores[bounds[i] : bounds[i + 1]] = scores[i]
    shot_scores = [float(frame_scores[s : e + 1].mean()) for s, e in change_points]
    chosen = knapsack(shot_scores, list(n_frame_per_seg), int(np.floor(n_frames * proportion)))
    summary = np.zeros(n_frames)
    for i in chosen:
        s, e = change_points[i]
        summary[s : e + 1] = 1
    return summary


def max_fscore(machine, user_summaries) -> float:
    best = 0.0
    for user in user_summaries:
        n = min(len(user), len(machine))
        m, u = machine[:n], user[:n]
        overlap = (m * u).sum()
        if overlap == 0:
            continue
        p, r = overlap / m.sum(), overlap / u.sum()
        best = max(best, 2 * p * r / (p + r))
    return 100.0 * best


def summarise(name, values):
    v = np.asarray(values, dtype=float)
    print(f"{name:34s} mean={v.mean():8.4f} std={v.std():8.4f} min={v.min():8.4f} max={v.max():8.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-root", required=True, help="checkout of commit 968f6e1")
    ap.add_argument("--h5", required=True)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    res = {k: [] for k in ["repo_metric_randomK", "std_uniform_random_scores", "std_randomK_to_shots", "r_vd", "r_vr"]}
    with h5py.File(args.h5, "r") as f:
        for key in f.keys():
            g = f[key]
            x = g["features"][()]
            n = len(x)
            cps, nf = g["change_points"][()], int(g["n_frames"][()])
            nfps, picks, users = g["n_frame_per_seg"][()], g["picks"][()], g["user_summary"][()]
            for _ in range(args.trials):
                idx = np.sort(rng.choice(n, args.K, replace=False))
                res["repo_metric_randomK"].append(compute_fscore(indices_to_binary_summary(idx, n), g["gtsummary"][()]))
                feats = torch.tensor(x[idx])
                res["r_vd"].append(compute_diversity_reward(feats, idx))
                res["r_vr"].append(compute_representativeness_reward(feats))
                res["std_uniform_random_scores"].append(max_fscore(generate_summary(rng.random(n), cps, nf, nfps, picks), users))
                kf = np.zeros(n)
                kf[idx] = 1
                res["std_randomK_to_shots"].append(max_fscore(generate_summary(kf, cps, nf, nfps, picks), users))
    print(f"== Random-summary diagnostics ({args.trials} trials x all videos, K={args.K})")
    for k, v in res.items():
        summarise(k, v)

    print("\n== One training epoch of the existing trainer (fold 0, CPU)")
    train = VideoDataset(args.h5, "train", fold=0)
    test = VideoDataset(args.h5, "test", fold=0)
    trainer = PRLVSTrainer(device="cpu", K=args.K)
    h0 = {k: v.clone() for k, v in trainer.h_policy.state_dict().items()}
    v0 = {k: v.clone() for k, v in trainer.v_policy.state_dict().items()}
    lengths: list[int] = []
    original_update = trainer.update

    def recording_update(trajectory, *rest):
        lengths.append(len(trajectory))
        return original_update(trajectory, *rest)

    trainer.update = recording_update
    t0 = time.time()
    info = trainer.train_epoch(train, 0)
    print(f"train videos={len(train)} test videos={len(test)} epoch_seconds={time.time() - t0:.2f}")
    print("epoch info:", info)
    print("episode lengths:", lengths)
    dh = sum((trainer.h_policy.state_dict()[k] - h0[k]).abs().sum().item() for k in h0)
    dv = sum((trainer.v_policy.state_dict()[k] - v0[k]).abs().sum().item() for k in v0)
    print(f"L1 parameter change: horizontal={dh:.3f} vertical={dv:.3f}")
    scores = [evaluate_fscore(trainer, test, args.K) for _ in range(5)]
    print("repo metric on fold-0 test set, 5 repeated evaluations:", [round(s, 2) for s in scores])


if __name__ == "__main__":
    main()
