"""Does the trained policy improve its own (unsupervised) objective at test time?

For each finished run, re-load the final checkpoint and compare, on the fold's
test videos and the same fixed initial summaries used for evaluation:
  r_v(initial summary)  vs  r_v(final summary after greedy editing)
plus the share of episodes that terminate early (order violation) and the mean
number of edit steps. Writes experiments/results/policy_analysis.json.

    python scripts/analyze_policy.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config  # noqa: E402
from src.data.dataset import load_videos  # noqa: E402
from src.rl.rewards import diversity_reward, representativeness_reward  # noqa: E402
from src.rl.trainer import PRLVSTrainer  # noqa: E402

torch.set_num_threads(1)
RESULTS = Path("experiments/results")


def rewards(video, sel, mode):
    x = torch.as_tensor(video.features)
    s = x[torch.as_tensor(sel)]
    return diversity_reward(s, sel), representativeness_reward(s, x, mode)


out = {}
for name in [p + n for p in ("", "lrstudy_") for n in ("prlvs_baseline", "prlvs_self_attention", "prlvs_cross_attention")]:
    rows = []
    for rec_path in sorted((RESULTS / name).glob("seed*/fold*.json")):
        rec = json.loads(rec_path.read_text())
        cfg = Config(**rec["config"])
        videos = load_videos(cfg.h5_path)
        tr = PRLVSTrainer(cfg, 0)
        tr.load(rec["checkpoint"])
        for v in rec["videos"]:
            video = videos[v["key"]]
            for r in v["runs"]:
                init, final, steps = tr.summarise(video, r["init_seed"])
                assert final.tolist() == r["keyframes"], "checkpoint does not reproduce the recorded summary"
                d0, rep0 = rewards(video, init, cfg.r_vr_mode)
                d1, rep1 = rewards(video, final, cfg.r_vr_mode)
                rows.append({"r_vd_init": d0, "r_vd_final": d1, "r_vr_init": rep0, "r_vr_final": rep1,
                             "steps": steps, "early_stop": steps < cfg.T,
                             "frames_changed": int((np.asarray(init) != np.asarray(final)).sum())})
    if not rows:
        continue
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    agg["r_v_init"] = 0.5 * agg["r_vd_init"] + 0.5 * agg["r_vr_init"]
    agg["r_v_final"] = 0.5 * agg["r_vd_final"] + 0.5 * agg["r_vr_final"]
    agg["n_episodes"] = len(rows)
    out[name] = agg
    print(name, {k: round(v, 4) for k, v in agg.items()})
(RESULTS / "policy_analysis.json").write_text(json.dumps(out, indent=1))
