"""Generate the committed 5-fold split file. Run once; the output is versioned."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_videos  # noqa: E402
from src.data.splits import make_kfold_splits, save_splits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--h5", default="data/eccv16_dataset_summe_google_pool5.h5")
ap.add_argument("--out", default="splits/summe_5fold.json")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
keys = list(load_videos(args.h5))
splits = make_kfold_splits(keys, args.folds, args.seed)
save_splits(splits, args.out)
for i, s in enumerate(splits):
    print(f"fold {i}: test={s['test_keys']}")
