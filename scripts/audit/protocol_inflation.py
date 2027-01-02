import sys, json, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from src.config import load_config
from src.data.dataset import load_videos
from src.data.splits import load_splits
from src.evaluation.summe_protocol import scores_to_summary, evaluate_summary, keyframes_to_scores
cfg = load_config("configs/prlvs_baseline.yaml"); videos = load_videos(cfg.h5_path); keys = list(videos)
def F(v, s): return evaluate_summary(scores_to_summary(s, v.change_points, v.n_frame_per_seg, v.n_frames, v.picks, 0.15), v.user_summary, "max")
C = 30  # pretend 30 checkpoints, each = an independent random key-frame selector
Fv = {k: np.array([F(v, keyframes_to_scores(np.random.default_rng(1000 * i + c).choice(v.n_steps, 10, replace=False), v.n_steps)) for c in range(C)]) for i, (k, v) in enumerate(videos.items())}
out = {}
for name, path in (("disjoint_5fold", cfg.split_path), ("pglsum_random_80_20", "splits/pglsum_summe_random_splits.json")):
    splits = load_splits(path) if name == "disjoint_5fold" else json.load(open(path))
    honest, picked = [], []
    for sp in splits:
        M = np.stack([Fv[k] for k in sp["test_keys"]])  # videos x checkpoints
        honest.append(M[:, 0].mean()); picked.append(M.mean(0).max())
    cover = len({k for sp in splits for k in sp["test_keys"]})
    out[name] = {"random_kf_one_checkpoint": round(float(np.mean(honest)), 2), "random_kf_best_of_30_on_test": round(float(np.mean(picked)), 2), "videos_ever_tested": cover}
print(json.dumps(out, indent=1))
