"""Train + evaluate one fold with one seed.

    python scripts/train.py --config configs/prlvs_baseline.yaml --fold 0 --seed 0
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.experiment import run_fold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=None, help="override (smoke tests only)")
ap.add_argument("--results-dir", default="experiments/results")
ap.add_argument("--checkpoint-dir", default="checkpoints")
args = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
cfg = load_config(args.config, epochs=args.epochs)
r = run_fold(cfg, args.fold, args.seed, args.results_dir, args.checkpoint_dir)
print(f"fold {args.fold} seed {args.seed}: F={r['f_score']:.2f} tau={r['kendall_tau']:.3f} rho={r['spearman_rho']:.3f}")
