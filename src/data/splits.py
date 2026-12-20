"""Train/test splits.

Primary protocol: 5 disjoint folds (every video is tested exactly once),
generated once from a fixed seed and committed to ``splits/``. All model
configurations use the same file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def make_kfold_splits(keys: list[str], n_folds: int = 5, seed: int = 42) -> list[dict[str, list[str]]]:
    """Seeded permutation into ``n_folds`` disjoint test folds (sizes differ by at most 1)."""
    if n_folds < 2 or n_folds > len(keys):
        raise ValueError(f"n_folds must be in [2, {len(keys)}]")
    order = np.random.default_rng(seed).permutation(len(keys))
    shuffled = [keys[i] for i in order]
    folds = np.array_split(np.arange(len(keys)), n_folds)
    splits = []
    for idx in folds:
        test = sorted((shuffled[i] for i in idx), key=keys.index)
        train = [k for k in keys if k not in set(test)]
        splits.append({"train_keys": train, "test_keys": test})
    return splits


def save_splits(splits: list[dict[str, list[str]]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits, f, indent=2)


def load_splits(path: str | Path) -> list[dict[str, list[str]]]:
    with open(path) as f:
        splits = json.load(f)
    for i, s in enumerate(splits):
        overlap = set(s["train_keys"]) & set(s["test_keys"])
        if overlap:
            raise ValueError(f"split {i}: train/test overlap {sorted(overlap)}")
    return splits
