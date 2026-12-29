"""Train the model used by the web demo: PRLVS baseline at the paper's settings on all 25 SumMe videos.

All test numbers come from the 5-fold cross-validation; this model has no held-out evaluation of its own.

    python scripts/train_deploy_model.py --config configs/prlvs_baseline.yaml --seed 0 --out checkpoints/deploy/prlvs_baseline_all.pt
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data.dataset import load_videos  # noqa: E402
from src.rl.trainer import PRLVSTrainer  # noqa: E402
from src.utils.seed import git_commit, set_seed  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/prlvs_baseline.yaml")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--out", default="checkpoints/deploy/prlvs_baseline_all.pt")
args = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
cfg = load_config(args.config, epochs=args.epochs)
set_seed(args.seed)
videos = [v for v in load_videos(cfg.h5_path).values() if v.n_steps > cfg.K]
trainer = PRLVSTrainer(cfg, args.seed)
t0 = time.time()
for epoch in range(cfg.epochs):
    s = trainer.train_epoch(videos)
    if (epoch + 1) % 10 == 0 or epoch == 0:
        logging.info("epoch=%d r_v=%.4f r_h=%.5f len=%.1f", epoch + 1, s["mean_r_v"], s["mean_r_h"], s["episode_len"])
trainer.save(args.out, seed=args.seed, epochs=cfg.epochs, videos=len(videos), train_seconds=time.time() - t0, git_commit=git_commit())
print("saved", args.out)
