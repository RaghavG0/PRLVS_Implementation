"""Does maximising the paper's unsupervised reward r_v pick good summaries? Reward-optimal key frames, no RL."""
import sys, json
import numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from src.config import load_config
from src.data.dataset import load_videos
from src.rl.rewards import vertical_reward
from src.evaluation.summe_protocol import scores_to_summary, evaluate_summary, keyframes_to_scores
cfg = load_config("configs/prlvs_baseline.yaml"); videos = load_videos(cfg.h5_path)
def F(v, s): return evaluate_summary(scores_to_summary(s, v.change_points, v.n_frame_per_seg, v.n_frames, v.picks, 0.15), v.user_summary, "max")
res = {"facility_location_greedy": [], "hill_climb_rv": [], "rv_random": [], "rv_fl": [], "rv_hc": [], "uniform_spacing": []}
for k, v in videos.items():
    X = torch.as_tensor(v.features); n = len(X); K = cfg.K
    D = torch.cdist(X, X)
    sel = []; cur = torch.full((n,), float("inf"))
    for _ in range(K):  # greedy facility location = maximise r_vr (drdsn mode)
        cand = torch.minimum(cur[None, :], D).mean(1)
        if sel: cand[sel] = float("inf")
        j = int(cand.argmin()); sel.append(j); cur = torch.minimum(cur, D[j])
    fl = np.sort(sel)
    rv = lambda s: vertical_reward(X[np.sort(s)], np.sort(s), X, "drdsn")
    res["facility_location_greedy"].append(F(v, keyframes_to_scores(fl, n))); res["rv_fl"].append(rv(fl))
    rng = np.random.default_rng(0); best, bestv = None, -1
    for r in range(5):  # hill-climb directly on r_v with the paper's moves (±tau_l, ±1)
        s = np.sort(rng.choice(n, K, replace=False)); val = rv(s)
        if r == 0: res["rv_random"].append(val)
        tl = max(1, n // 50); improved = True
        while improved:
            improved = False
            for i in range(K):
                for d in (-tl, tl, -1, 1):
                    c = s.copy(); c[i] = np.clip(c[i] + d, 0, n - 1)
                    if np.any(np.diff(c) <= 0): continue
                    cv = rv(c)
                    if cv > val + 1e-9: s, val, improved = c, cv, True
        if val > bestv: best, bestv = s, val
    res["hill_climb_rv"].append(F(v, keyframes_to_scores(best, n))); res["rv_hc"].append(bestv)
    res["uniform_spacing"].append(F(v, keyframes_to_scores(np.linspace(0, n - 1, K).round().astype(int), n)))
print(json.dumps({k: round(float(np.mean(x)), 3) for k, x in res.items()}, indent=1))
