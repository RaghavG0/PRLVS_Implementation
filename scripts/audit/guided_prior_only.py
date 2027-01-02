"""Ablation: the importance-guided policy *before* any RL (epoch 0), on the test folds.

It rebuilds the same trainer as run_fold (same seed, same training videos, same order), runs only the importance
pre-training, and evaluates greedy summaries on the test videos. Comparing it with the full run shows how much
of the gain comes from RL and how much from the pre-trained importance guidance.

    python scripts/audit/guided_prior_only.py configs/prlvs_guided_aug.yaml
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.data.dataset import load_videos  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.evaluation.evaluate import evaluate_keyframe_model  # noqa: E402
from src.rl.trainer import PRLVSTrainer  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

torch.set_num_threads(1)


def main():
    cfg = load_config(sys.argv[1])
    videos = load_videos(ROOT / cfg.h5_path)
    keys = list(videos)
    extra = []
    for path in cfg.extra_train_h5:
        tag = Path(path).stem.replace("eccv16_dataset_", "").split("_google")[0]
        extra += [dataclasses.replace(v, key=f"{tag}/{k}") for k, v in load_videos(ROOT / path).items() if v.n_steps > cfg.K]
    out = {}
    for fold, sp in enumerate(load_splits(ROOT / cfg.split_path)):
        seed = 0
        set_seed(seed)
        rec = json.loads((ROOT / f"experiments/results/{cfg.name}/seed{seed}/fold{fold}.json").read_text())
        train = [videos[k] for k in rec["train_keys"] if videos[k].n_steps > cfg.K] + extra
        tr = PRLVSTrainer(cfg, seed)
        tr.pretrain_importance(train, cfg.pretrain_importance_updates)
        test = [videos[k] for k in sp["test_keys"]]
        f = evaluate_keyframe_model(lambda v, s: tr.summarise(v, s)[1], test, [keys.index(k) for k in sp["test_keys"]],
                                    cfg.eval_inits)["f_score"]
        out[fold] = {"prior_only": round(f, 2), "full_run": round(rec["f_score"], 2),
                     "best_epoch": rec["model_selection"]["best_epoch"]}
        print(fold, out[fold], flush=True)
    out["mean_prior_only"] = round(float(np.mean([out[f]["prior_only"] for f in range(5)])), 2)
    p = ROOT / "experiments/audit/guided_prior_only.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old[cfg.name] = out
    p.write_text(json.dumps(old, indent=1))
    print(out["mean_prior_only"])


if __name__ == "__main__":
    main()
