"""Apply the pre-registered learning-rate rule (configs/lr_selection/README.md).

Criterion: mean training r_v over the last 30 epochs, fold 0, seed 0. Uses no labels
and no test videos; test F-scores in the same files are deliberately not read.
"""

import json
from pathlib import Path

runs = {
    "1e-5 (paper)": Path("experiments/results/prlvs_baseline/seed0/fold0.json"),
    "1e-4": Path("experiments/lr_selection/lrsel_baseline_lr1e4/seed0/fold0.json"),
    "1e-3": Path("experiments/lr_selection/lrsel_baseline_lr1e3/seed0/fold0.json"),
}
crit = {}
for lr, p in runs.items():
    hist = json.loads(p.read_text())["history"]
    crit[lr] = sum(h["mean_r_v"] for h in hist[-30:]) / 30
    print(f"lr {lr:13s} mean training r_v (last 30 epochs) = {crit[lr]:.4f}")
c4, c3 = crit["1e-4"], crit["1e-3"]
chosen = "1e-4" if (c4 >= c3 or abs(c4 - c3) < 0.005) else "1e-3"
if crit[chosen] <= crit["1e-5 (paper)"]:
    chosen = "1e-5 (paper)"
print("selected:", chosen)
Path("experiments/lr_selection/selection.json").write_text(json.dumps({"criterion": crit, "selected": chosen}, indent=1))
