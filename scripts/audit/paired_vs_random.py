"""Per-video paired comparison of a run (seed 0, 5 folds) against random key frames (the same 5 starting summaries).

Reports mean difference over the 25 SumMe test videos, a 95% bootstrap CI (10,000 resamples of videos), a
Wilcoxon signed-rank p-value, and how many videos improve. One training seed only: this measures test-video
variation, not training-seed variation.

    python scripts/audit/paired_vs_random.py prlvs_guided_aug prlvs_guided_cross_aug
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]


def per_video(name, key="f_score"):
    out = {}
    for f in range(5):
        r = json.loads((ROOT / f"experiments/results/{name}/seed0/fold{f}.json").read_text())
        out.update({v["key"]: v[key] for v in r["videos"]})
    return out


def main():
    rnd = per_video("random_keyframes")
    res = {}
    for name in sys.argv[1:]:
        m = per_video(name)
        d = np.array([m[k] - rnd[k] for k in sorted(rnd)])
        boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
        res[name] = {"mean_model": round(float(np.mean(list(m.values()))), 2), "mean_random": round(float(np.mean(list(rnd.values()))), 2),
                     "mean_diff": round(float(d.mean()), 2), "ci95": [round(float(x), 2) for x in np.percentile(boot, [2.5, 97.5])],
                     "wilcoxon_p": round(float(wilcoxon(d).pvalue), 4), "videos_better": int((d > 0).sum()), "videos_worse": int((d < 0).sum())}
        print(name, res[name])
    p = ROOT / "experiments/audit/paired_vs_random.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps({**old, **res}, indent=1))


if __name__ == "__main__":
    main()
