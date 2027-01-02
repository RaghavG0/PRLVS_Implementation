"""Make the OVP and YouTube feature files usable for training, and record TVSum as is.

The public eccv16 OVP/YouTube files (same GoogLeNet pool5 features as SumMe) hold only ``features``, ``gtscore`` and
``gtsummary``. They have no shots, no per-annotator summaries and no original-frame indices. This script writes
complete copies with:

    change_points / n_frame_per_seg  KTS on the features, about one shot per 10 sampled frames (as in SumMe/TVSum)
    picks = arange(n), n_frames = n  the sampled frames are treated as the frames
    user_summary = gtsummary[None]   one "annotator": the file's own binary summary

These videos are only ever used for *training* (the Augmented setting of the paper, Table 5, following [8]).
No test number is computed on them.

    python scripts/prepare_extra_data.py   # reads data/extra/*.h5, writes data/extra/*_complete.h5
"""

import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp" / "api"))
from app.kts import default_segments, segment  # noqa: E402


def main():
    for name in ["ovp", "youtube"]:
        src = ROOT / f"data/extra/eccv16_dataset_{name}_google_pool5.h5"
        dst = ROOT / f"data/extra/eccv16_dataset_{name}_google_pool5_complete.h5"
        with h5py.File(src, "r") as f, h5py.File(dst, "w") as g:
            for key in f:
                feats = np.asarray(f[key]["features"], np.float32)
                n = len(feats)
                bounds = np.array(segment(feats, default_segments(n)), dtype=np.int64)
                out = g.create_group(key)
                out["features"] = feats
                out["gtscore"] = np.asarray(f[key]["gtscore"], np.float32)
                out["gtsummary"] = np.asarray(f[key]["gtsummary"], np.float32)
                out["user_summary"] = np.asarray(f[key]["gtsummary"], np.float32)[None]
                out["change_points"] = bounds
                out["n_frame_per_seg"] = bounds[:, 1] - bounds[:, 0] + 1
                out["n_frames"] = n
                out["picks"] = np.arange(n, dtype=np.int64)
                out["video_name"] = f"{name}_{key}"
        print("wrote", dst, flush=True)


if __name__ == "__main__":
    main()
