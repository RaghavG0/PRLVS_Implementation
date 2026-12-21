"""Run every (fold, seed) of one or more configurations in parallel CPU processes.

    python scripts/run_cross_validation.py --config configs/prlvs_baseline.yaml --seeds 0 1 2 --workers 4
"""

import argparse
import logging
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _job(args):
    config_path, fold, seed, epochs, results_dir, ckpt_dir = args
    import torch

    torch.set_num_threads(1)
    from src.config import load_config
    from src.experiment import run_fold

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config(config_path, epochs=epochs)
    out = Path(results_dir) / cfg.name / f"seed{seed}" / f"fold{fold}.json"
    if out.exists():
        logging.info("skip existing %s", out)
        return str(out)
    run_fold(cfg, fold, seed, results_dir, ckpt_dir)
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True, help="one or more configs; jobs run in the given order")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--results-dir", default="experiments/results")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    a = ap.parse_args()
    jobs = [(c, f, s, a.epochs, a.results_dir, a.checkpoint_dir) for c in a.config for s in a.seeds for f in a.folds]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for path in pool.imap_unordered(_job, jobs):
            print("done", path, flush=True)


if __name__ == "__main__":
    main()
