"""
Dataset loading for PRLVS
Paper protocol: 5-fold cross validation
"""

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class VideoDataset(Dataset):
    """
    Loads benchmark .h5 files:

    eccv16_dataset_summe_google_pool5.h5
    eccv16_dataset_tvsum_google_pool5.h5

    Structure:

    video_key/
        features   -> (N,1024)
        gtscore    -> (N,)
        gtsummary  -> (N,)
    """

    def __init__(
        self,
        h5_path,
        split="train",
        fold=0,
        n_folds=5,
        seed=42,
    ):
        super().__init__()

        if split not in ["train", "test"]:
            raise ValueError(
                f"split must be 'train' or 'test', got {split}"
            )

        if not (0 <= fold < n_folds):
            raise ValueError(
                f"fold must be in [0,{n_folds-1}]"
            )

        self.h5_path = h5_path
        self.split = split
        self.fold = fold
        self.n_folds = n_folds
        self.seed = seed
        self.data = []

        with h5py.File(h5_path, "r") as f:
            video_keys = sorted(list(f.keys()))

        # reproducible fold shuffle
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(video_keys))
        video_keys = [video_keys[i] for i in perm]

        fold_size = len(video_keys) // n_folds
        start = fold * fold_size

        if fold == n_folds - 1:
            end = len(video_keys)
        else:
            end = start + fold_size

        test_keys = video_keys[start:end]
        train_keys = video_keys[:start] + video_keys[end:]

        keys = train_keys if split == "train" else test_keys

        with h5py.File(h5_path, "r") as f:
            for key in keys:
                grp = f[key]

                features = np.asarray(
                    grp["features"],
                    dtype=np.float32,
                )

                gtscore = np.asarray(
                    grp["gtscore"],
                    dtype=np.float32,
                )

                gtsummary = np.asarray(
                    grp["gtsummary"],
                    dtype=np.float32,
                )

                self.data.append(
                    {
                        "key": key,
                        "features": features,
                        "gtscore": gtscore,
                        "gtsummary": gtsummary,
                        "n_frames": int(features.shape[0]),
                    }
                )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]

        return {
            "key": x["key"],
            "features": torch.from_numpy(x["features"]),
            "gtscore": torch.from_numpy(x["gtscore"]),
            "gtsummary": torch.from_numpy(x["gtsummary"]),
            "n_frames": x["n_frames"],
        }