"""Diagnostic: does a trained policy improve its *training* videos, or only fail on test videos?

For each fold's final-epoch checkpoint, the greedy policy edits the same 5 random starting summaries per video.
We report F after editing minus F of the untouched starts, on the fold's training videos and on its test videos.
Training gain ~ test gain ~ 0: the policy learned nothing (optimisation / reward / what it sees).
Training gain >> test gain: it memorised the training videos (too little data).

    python scripts/audit/train_vs_test.py prlvs_sv_lr1e4 prlvs_sv_look_lr1e4
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import Config  # noqa: E402
from src.data.dataset import load_videos  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.evaluation.evaluate import evaluate_keyframe_model  # noqa: E402
from src.rl.environment import VideoSumEnv  # noqa: E402
from src.rl.trainer import PRLVSTrainer  # noqa: E402

torch.set_num_threads(1)


def initial(video, seed, cfg):
    env = VideoSumEnv(video.features, K=cfg.K, tau_l=cfg.tau_l_value, tau_s=cfg.tau_s)
    env.reset(np.random.default_rng(seed))
    return np.array(env.selected)


def main():
    videos = load_videos(ROOT / "data/eccv16_dataset_summe_google_pool5.h5")
    keys = list(videos)
    splits = load_splits(ROOT / "splits/summe_5fold.json")
    out = {}
    for name in sys.argv[1:]:
        rows = []
        for fold in range(5):
            ckpt = ROOT / f"checkpoints/{name}/seed0_fold{fold}.pt"
            if not ckpt.exists():
                continue
            raw = torch.load(ckpt, map_location="cpu", weights_only=False)
            cfg = Config(**raw["config"])
            tr = PRLVSTrainer(cfg, 0)
            tr.h_policy.load_state_dict(raw["h_policy"])
            tr.v_policy.load_state_dict(raw["v_policy"])
            rec = json.loads((ROOT / f"experiments/results/{name}/seed0/fold{fold}.json").read_text())
            row = {"fold": fold}
            for part, ks in (("train", rec["train_keys"]), ("test", splits[fold]["test_keys"])):
                vs, idx = [videos[k] for k in ks], [keys.index(k) for k in ks]
                pol = evaluate_keyframe_model(lambda v, s: tr.summarise(v, s)[1], vs, idx, cfg.eval_inits)["f_score"]
                start = evaluate_keyframe_model(lambda v, s: initial(v, s, cfg), vs, idx, cfg.eval_inits)["f_score"]
                row[part] = {"policy": round(pol, 2), "start": round(start, 2), "gain": round(pol - start, 2)}
            rows.append(row)
            print(name, row, flush=True)
        out[name] = {"folds": rows,
                     "mean_train_gain": round(float(np.mean([r["train"]["gain"] for r in rows])), 2),
                     "mean_test_gain": round(float(np.mean([r["test"]["gain"] for r in rows])), 2)}
        print(name, "train gain", out[name]["mean_train_gain"], "test gain", out[name]["mean_test_gain"], flush=True)
    p = ROOT / "experiments/audit/train_vs_test.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps({**old, **out}, indent=1))


if __name__ == "__main__":
    main()
