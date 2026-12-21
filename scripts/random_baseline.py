"""Random baselines under exactly the same protocol, splits and initialisation seeds.

* random_keyframes: K random key frames. These are the *same* initial summaries
  the PRLVS models start from at test time, i.e. PRLVS with zero edit steps.
* random_scores: i.i.d. uniform frame scores (the usual "random summary" floor).

    python scripts/random_baseline.py --config configs/prlvs_baseline.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data.dataset import load_videos  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.evaluation.evaluate import evaluate_keyframe_model, evaluate_scores, init_seeds  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/prlvs_baseline.yaml")
ap.add_argument("--results-dir", default="experiments/results")
args = ap.parse_args()
cfg = load_config(args.config)
videos = load_videos(cfg.h5_path)
keys = list(videos)
splits = load_splits(cfg.split_path)


def random_keyframes(video, seed):
    return np.sort(np.random.default_rng(seed).choice(video.n_steps, size=cfg.K, replace=False))


for fold, split in enumerate(splits):
    test = [videos[k] for k in split["test_keys"]]
    idx = [keys.index(k) for k in split["test_keys"]]
    rk = evaluate_keyframe_model(random_keyframes, test, idx, cfg.eval_inits, cfg.summary_proportion, "max")
    rs_videos = []
    for v, i in zip(test, idx):
        runs = [evaluate_scores(v, np.random.default_rng(s).random(v.n_steps), cfg.summary_proportion, "max") for s in init_seeds(i, cfg.eval_inits)]
        rs_videos.append({"key": v.key, **{m: float(np.nanmean([r[m] for r in runs])) for m in ("f_score", "kendall_tau", "spearman_rho")}})
    rs = {m: float(np.nanmean([v[m] for v in rs_videos])) for m in ("f_score", "kendall_tau", "spearman_rho")}
    rs["videos"] = rs_videos
    for name, res in (("random_keyframes", rk), ("random_scores", rs)):
        out = Path(args.results_dir) / name / "seed0" / f"fold{fold}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"fold": fold, "seed": 0, "test_keys": split["test_keys"], **res}, indent=1))
    print(f"fold {fold}: random_keyframes F={rk['f_score']:.2f}  random_scores F={rs['f_score']:.2f}")
