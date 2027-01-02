"""Diagnostic: how far can the paper's moves get if they follow a *learned* importance estimate?

An MLP importance scorer (as in feature_learnability.py) is trained on the extra videos (TVSum, OVP, YouTube), or on
the extra videos plus the fold's SumMe training videos. From the same 5 random starting summaries used for every
model, we greedily apply the paper's moves (±tau_l, ±tau_s, frames kept ordered) that most increase the predicted
importance of the 10 frames, for T steps. No test label is used. This is roughly the best an importance-aware
PRLVS policy could do with a perfect grasp of that scorer.

    python scripts/audit/guided_ceiling.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/audit"))
from feature_learnability import load_extra, norm, train_mlp  # noqa: E402
from src.data.dataset import load_videos  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.evaluation.evaluate import evaluate_keyframe_model  # noqa: E402
from src.rl.environment import VideoSumEnv  # noqa: E402

torch.set_num_threads(1)


def climb(video, seed, s, T):
    env = VideoSumEnv(video.features, K=10)
    env.reset(np.random.default_rng(seed))
    for _ in range(T):
        best, move = 0.0, None
        for a_h in range(env.K):
            valid = env.valid_moves(a_h)
            for a_v, d in env.deltas.items():
                if not valid[a_v]:
                    continue
                new = int(np.clip(env.selected[a_h] + d, 0, env.N - 1))
                gain = s[new] - s[env.selected[a_h]]
                if gain > best:
                    best, move = gain, (a_h, new)
        if move is None:
            break
        env.selected[move[0]] = move[1]
    return env.selected.copy()


def main():
    videos = load_videos(ROOT / "data/eccv16_dataset_summe_google_pool5.h5")
    keys = list(videos)
    splits = load_splits(ROOT / "splits/summe_5fold.json")
    extra = load_extra()
    res = {}
    for setting in ["extra_only", "summe_plus_extra"]:
        for T in (10, 20, 50):
            res[f"{setting}_T{T}"] = []
        for fold, sp in enumerate(splits):
            data = extra + ([(videos[k].features, norm(videos[k].gtscore)) for k in sp["train_keys"]] if setting != "extra_only" else [])
            net = train_mlp(data, 0)
            test = [videos[k] for k in sp["test_keys"]]
            with torch.no_grad():
                scores = {v.key: net(torch.from_numpy(v.features)).squeeze(-1).numpy() for v in test}
            for T in (10, 20, 50):
                f = evaluate_keyframe_model(lambda v, seed: climb(v, seed, scores[v.key], T), test,
                                            [keys.index(k) for k in sp["test_keys"]], 5)["f_score"]
                res[f"{setting}_T{T}"].append(round(f, 2))
            print(setting, fold, {k: v[-1] for k, v in res.items() if k.startswith(setting)}, flush=True)
    summary = {k: {"per_fold": v, "mean": round(float(np.mean(v)), 2)} for k, v in res.items()}
    print({k: v["mean"] for k, v in summary.items()})
    (ROOT / "experiments/audit/guided_ceiling.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
