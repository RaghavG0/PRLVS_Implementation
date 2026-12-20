"""Loader for the public eccv16 SumMe/TVSum feature files.

Each video group in ``eccv16_dataset_summe_google_pool5.h5`` contains
(shapes for SumMe ``video_1``)::

    features         (300, 1024)  GoogLeNet pool5, 2 fps (every 15th frame), L2-normalised
    gtscore          (300,)       mean human importance at the sub-sampled frames
    gtsummary        (300,)       binary summary derived from gtscore
    user_summary     (15, 4494)   one binary summary per annotator at the original frame rate
    change_points    (30, 2)      KTS shot boundaries [start, end] in original frames
    n_frame_per_seg  (30,)        shot lengths
    n_frames         ()           number of original frames
    picks            (300,)       original frame index of every sub-sampled frame
    video_name       ()           e.g. b'Air_Force_One'
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class Video:
    key: str
    name: str
    features: np.ndarray  # (N, D) float32
    gtscore: np.ndarray  # (N,)
    user_summary: np.ndarray  # (U, n_frames)
    change_points: np.ndarray  # (S, 2)
    n_frame_per_seg: np.ndarray  # (S,)
    n_frames: int
    picks: np.ndarray  # (N,)

    @property
    def n_steps(self) -> int:
        return int(self.features.shape[0])


def _video_sort_key(key: str) -> tuple[int, str]:
    tail = key.rsplit("_", 1)[-1]
    return (int(tail), key) if tail.isdigit() else (10**9, key)


def load_videos(h5_path: str | Path) -> dict[str, Video]:
    """Load every video in the h5 file into memory (SumMe is ~37 MB)."""
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for download instructions.")
    videos: dict[str, Video] = {}
    with h5py.File(path, "r") as f:
        for key in sorted(f.keys(), key=_video_sort_key):
            g = f[key]
            name = g["video_name"][()] if "video_name" in g else key
            videos[key] = Video(
                key=key,
                name=name.decode() if isinstance(name, bytes) else str(name),
                features=np.asarray(g["features"], dtype=np.float32),
                gtscore=np.asarray(g["gtscore"], dtype=np.float32),
                user_summary=np.asarray(g["user_summary"], dtype=np.float32),
                change_points=np.asarray(g["change_points"], dtype=np.int64),
                n_frame_per_seg=np.asarray(g["n_frame_per_seg"], dtype=np.int64),
                n_frames=int(np.asarray(g["n_frames"])),
                picks=np.asarray(g["picks"], dtype=np.int64),
            )
    return videos
