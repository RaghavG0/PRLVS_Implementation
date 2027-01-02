"""Ceiling check for every reading of the paper's vertical reward r_v (Eq. 3-5): search for the key frames with the
highest reward, then score them with the standard protocol. The horizontal reward (Eq. 6-7) depends only on the
policy's own probabilities in every reading, so it cannot prefer any frames and is not searched."""
import itertools, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config
from src.data.dataset import load_videos
from src.evaluation.summe_protocol import scores_to_summary, evaluate_summary, keyframes_to_scores

cfg = load_config("configs/prlvs_baseline.yaml"); videos = load_videos(cfg.h5_path); K = cfg.K
def F(v, s): return evaluate_summary(scores_to_summary(s, v.change_points, v.n_frame_per_seg, v.n_frames, v.picks, 0.15), v.user_summary, "max")

def make_reward(X, Xn, D, far, rep):
    def r(sel):
        sel = np.sort(sel); xs = Xn[sel]
        dis = 1 - xs @ xs.T
        if far is not None:
            pos = torch.as_tensor(sel); dis = torch.where((pos[:, None] - pos[None, :]).abs() > far, torch.ones_like(dis), dis)
        rd = float(dis[~torch.eye(K, dtype=torch.bool)].mean())
        if rep == "drdsn":
            rr = float(torch.exp(-D[:, sel].min(1).values.mean()))
        else:
            d = D[sel][:, sel].clone(); d.fill_diagonal_(float("inf")); rr = float(torch.exp(-d.min(1).values.mean()))
        return 0.5 * rd + 0.5 * rr
    return r

def search(n, r, rng, restarts=4):
    best, bestv = None, -1e9
    moves = sorted({1, 5, max(1, n // 50), 20})
    for _ in range(restarts):
        s = np.sort(rng.choice(n, K, replace=False)); val = r(s); improved = True
        while improved:
            improved = False
            for i in range(K):
                for d in moves:
                    for sign in (-1, 1):
                        c = s.copy(); c[i] = np.clip(c[i] + sign * d, 0, n - 1)
                        if np.any(np.diff(c) <= 0): continue
                        cv = r(c)
                        if cv > val + 1e-9: s, val, improved = c, cv, True
        if val > bestv: best, bestv = s, val
    return best, bestv

out = {}
for far, rep in itertools.product([2, 20, None], ["drdsn", "literal"]):
    name = f"far={far}_rep={rep}"; fs, rv_opt, rv_rand = [], [], []
    for i, (k, v) in enumerate(videos.items()):
        X = torch.as_tensor(v.features); Xn = torch.nn.functional.normalize(X, dim=1); D = torch.cdist(X, X); n = len(X)
        r = make_reward(X, Xn, D, far, rep); rng = np.random.default_rng(i)
        best, bv = search(n, r, rng); fs.append(F(v, keyframes_to_scores(best, n))); rv_opt.append(bv)
        rv_rand.append(r(np.random.default_rng(100 + i).choice(n, K, replace=False)))
    out[name] = {"F_of_reward_optimal_frames": round(float(np.mean(fs)), 2), "reward_random": round(float(np.mean(rv_rand)), 3), "reward_optimum": round(float(np.mean(rv_opt)), 3)}
    print(name, out[name], flush=True)
Path("experiments/audit/reward_readings.json").write_text(json.dumps(out, indent=1))
