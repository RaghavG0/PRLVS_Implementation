"""Eval-only audit diagnostics with the existing trained checkpoints (no training)."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from torch.distributions import Categorical
from src.config import load_config
from src.data.dataset import load_videos
from src.data.splits import load_splits
from src.rl.trainer import PRLVSTrainer
from src.evaluation.evaluate import init_seeds
from src.evaluation.summe_protocol import scores_to_summary, evaluate_summary, keyframes_to_scores

cfgname = sys.argv[1] if len(sys.argv) > 1 else "prlvs_baseline"
ckdir = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/prlvs_baseline"
M = 20  # rollouts for consensus scores
cfg = load_config(f"configs/{cfgname}.yaml") if Path(f"configs/{cfgname}.yaml").exists() else load_config(cfgname)
videos = load_videos(cfg.h5_path); keys = list(videos)
splits = load_splits(cfg.split_path)

def F(v, scores):
    return evaluate_summary(scores_to_summary(scores, v.change_points, v.n_frame_per_seg, v.n_frames, v.picks, 0.15), v.user_summary, "max")

def smooth(counts, width):
    if width <= 0: return counts.astype(float)
    x = np.arange(-3 * width, 3 * width + 1); k = np.exp(-x**2 / (2 * width**2))
    return np.convolve(counts.astype(float), k, mode="same")

def sim_scores(v, kf):
    x = v.features / np.linalg.norm(v.features, axis=1, keepdims=True)
    return (x @ x[kf].T).max(1)

@torch.no_grad()
def run(trainer, v, seed, stochastic, skip_invalid=False, T=None):
    env = trainer.make_env(v); rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed)
    obs = env.reset(rng); init = env.selected.copy(); steps = 0
    for _ in range(T or trainer.cfg.T):
        hl, _ = trainer.h_policy(obs)
        a_h = torch.multinomial(torch.softmax(hl, -1).reshape(-1), 1, generator=g).reshape(1) if stochastic else hl.argmax(-1)
        vl, _ = trainer.v_policy(obs, a_h)
        a_v = int(torch.multinomial(torch.softmax(vl, -1).reshape(-1), 1, generator=g)) if stochastic else int(vl.argmax(-1))
        res = env.step(int(a_h), a_v, torch.softmax(hl, -1)); steps += 1
        if res.done and not skip_invalid: break
        obs = env.observation()
    return init, env.selected.copy(), steps

rows = {k: [] for k in ["rand_kf_binary", "rand_scores", "oracle_top10_binary", "oracle_gtscore_dense",
                        "prlvs_greedy_binary", "prlvs_sample_binary", "prlvs_sample_skip_binary",
                        "rand_kf_consensus", "prlvs_sample_consensus", "prlvs_greedy_sim", "rand_kf_sim"]}
moved = {"greedy": [], "sample": [], "sample_skip": []}
t0 = time.time()
for fold, split in enumerate(splits):
    tr = PRLVSTrainer(cfg, 0); tr.load(f"{ckdir}/seed0_fold{fold}.pt"); tr.h_policy.eval(); tr.v_policy.eval()
    for k in split["test_keys"]:
        v = videos[k]; vi = keys.index(k); n = v.n_steps; seeds = init_seeds(vi, 5)
        rk, rs, pg, ps, pss, pgs, rks = [], [], [], [], [], [], []
        for s in seeds:
            kf = np.sort(np.random.default_rng(s).choice(n, size=cfg.K, replace=False))
            rk.append(F(v, keyframes_to_scores(kf, n))); rks.append(F(v, sim_scores(v, kf)))
            rs.append(F(v, np.random.default_rng(s).random(n)))
            i0, f0, _ = run(tr, v, s, False); pg.append(F(v, keyframes_to_scores(f0, n))); pgs.append(F(v, sim_scores(v, f0)))
            moved["greedy"].append(int((i0 != f0).sum()))
            i1, f1, _ = run(tr, v, s, True); ps.append(F(v, keyframes_to_scores(f1, n))); moved["sample"].append(int((i1 != f1).sum()))
            i2, f2, _ = run(tr, v, s, True, skip_invalid=True); pss.append(F(v, keyframes_to_scores(f2, n))); moved["sample_skip"].append(int((i2 != f2).sum()))
        rows["rand_kf_binary"].append(np.mean(rk)); rows["rand_scores"].append(np.mean(rs)); rows["rand_kf_sim"].append(np.mean(rks))
        rows["prlvs_greedy_binary"].append(np.mean(pg)); rows["prlvs_sample_binary"].append(np.mean(ps)); rows["prlvs_sample_skip_binary"].append(np.mean(pss))
        rows["prlvs_greedy_sim"].append(np.mean(pgs))
        top = np.argsort(-v.gtscore)[: cfg.K]; rows["oracle_top10_binary"].append(F(v, keyframes_to_scores(top, n)))
        rows["oracle_gtscore_dense"].append(F(v, v.gtscore))
        w = max(1, n // 50)
        c_r = np.zeros(n); c_p = np.zeros(n)
        for m in range(M):
            s = 50_000 + 1000 * vi + m
            kf = np.random.default_rng(s).choice(n, size=cfg.K, replace=False); c_r[kf] += 1
            _, f, _ = run(tr, v, s, True); c_p[f] += 1
        rows["rand_kf_consensus"].append(F(v, smooth(c_r, w))); rows["prlvs_sample_consensus"].append(F(v, smooth(c_p, w)))
    print(f"fold {fold} done {time.time()-t0:.0f}s", flush=True)
out = {k: round(float(np.mean(x)), 2) for k, x in rows.items()}
out["frames_moved_mean"] = {k: round(float(np.mean(x)), 2) for k, x in moved.items()}
out["per_video"] = {k: [round(float(a), 2) for a in x] for k, x in rows.items()}
Path(f"experiments/audit/{cfgname}.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "per_video"}, indent=1))
