"""Upper bound for any PRLVS policy: starting from the same random key frames used at test time, move frames with
the paper's actions (±tau_l, ±1) greedily on the TRUE F-score (uses labels: an oracle, not a method), for at most
T moves. Shows how much a perfect policy could gain within the paper's episode budget."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config
from src.data.dataset import load_videos
from src.evaluation.evaluate import init_seeds
from src.evaluation.summe_protocol import scores_to_summary, evaluate_summary, keyframes_to_scores
cfg = load_config("configs/prlvs_baseline.yaml"); videos = load_videos(cfg.h5_path); keys = list(videos)
def F(v, s): return evaluate_summary(scores_to_summary(keyframes_to_scores(s, v.n_steps), v.change_points, v.n_frame_per_seg, v.n_frames, v.picks, 0.15), v.user_summary, "max")
out = {}
for T in (10, 50, 200):
    res = []
    for k, v in videos.items():
        n = v.n_steps; tl = max(1, n // 50); fs = []
        for seed in init_seeds(keys.index(k), 5):
            s = np.sort(np.random.default_rng(seed).choice(n, 10, replace=False)); cur = F(v, s)
            for _ in range(T):
                best = None
                for i in range(10):
                    for d in (-tl, tl, -1, 1):
                        c = s.copy(); c[i] = np.clip(c[i] + d, 0, n - 1)
                        if np.any(np.diff(c) <= 0): continue
                        f = F(v, c)
                        if best is None or f > best[0]: best = (f, c)
                if best is None or best[0] <= cur: break
                cur, s = best
            fs.append(cur)
        res.append(np.mean(fs))
    out[f"T={T}"] = round(float(np.mean(res)), 2); print(T, out[f"T={T}"], flush=True)
Path("experiments/audit/reachable_ceiling.json").write_text(json.dumps(out, indent=1))
