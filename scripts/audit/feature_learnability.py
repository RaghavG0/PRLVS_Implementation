"""Diagnostic: can frame importance be learned from the GoogLeNet features at all, and does more data help?

A small MLP regresses each frame's human importance (gtscore, min-max scaled per video). It is *not* a summariser
we report; it measures how much signal about "which frames matter" the training videos contain. Its predictions are
turned into the same 10 binary key frames PRLVS outputs (top-10, and top-10 with at most one per KTS shot) and
scored with the standard SumMe protocol on the 5 disjoint test folds.

Training sets per fold: SumMe train (20 videos) | extra only (TVSum 50 + OVP 50 + YouTube 39) | both.

    python scripts/audit/feature_learnability.py [summe_only extra_only summe_plus_extra]
"""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.dataset import load_videos  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.evaluation.evaluate import evaluate_scores  # noqa: E402
from src.evaluation.summe_protocol import keyframes_to_scores  # noqa: E402

torch.set_num_threads(1)
K = 10
EXTRA = ["tvsum", "ovp", "youtube"]


def norm(x):
    x = np.asarray(x, dtype=np.float32)
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def load_extra():
    out = []
    for name in EXTRA:
        with h5py.File(ROOT / f"data/extra/eccv16_dataset_{name}_google_pool5.h5", "r") as f:
            for k in f:
                out.append((np.asarray(f[k]["features"], np.float32), norm(f[k]["gtscore"])))
    return out


def train_mlp(data, seed, updates=1600):
    """Same number of gradient steps (one video each) for every training set."""
    epochs = max(1, round(updates / len(data)))
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(1024, 256), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(256, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(len(data)):
            x, y = data[i]
            loss = torch.nn.functional.mse_loss(net(torch.from_numpy(x)).squeeze(-1), torch.from_numpy(y))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def top_per_shot(v, s):
    seg = np.searchsorted(v.change_points[:, 1], v.picks)  # shot of every sub-sampled frame
    best = {}
    for i in np.argsort(-s):
        best.setdefault(int(seg[i]), i)
        if len(best) == K:
            break
    return np.array(sorted(best.values()))


def main():
    videos = load_videos(ROOT / "data/eccv16_dataset_summe_google_pool5.h5")
    splits = load_splits(ROOT / "splits/summe_5fold.json")
    extra = load_extra()
    res = {}
    settings = sys.argv[1:] or ["summe_only", "extra_only", "summe_plus_extra"]
    for setting in settings:
        rows = {"top10": [], "top10_one_per_shot": [], "dense": []}
        for fold, sp in enumerate(splits):
            summe_train = [(videos[k].features, norm(videos[k].gtscore)) for k in sp["train_keys"]]
            data = {"summe_only": summe_train, "extra_only": extra, "summe_plus_extra": summe_train + extra}[setting]
            for seed in range(3):
                net = train_mlp(data, seed)
                fs = {k: [] for k in rows}
                for k in sp["test_keys"]:
                    v = videos[k]
                    with torch.no_grad():
                        s = net(torch.from_numpy(v.features)).squeeze(-1).numpy()
                    n = v.n_steps
                    fs["top10"].append(evaluate_scores(v, keyframes_to_scores(np.argsort(-s)[:K], n), 0.15, "max")["f_score"])
                    fs["top10_one_per_shot"].append(evaluate_scores(v, keyframes_to_scores(top_per_shot(v, s), n), 0.15, "max")["f_score"])
                    fs["dense"].append(evaluate_scores(v, s, 0.15, "max")["f_score"])
                for m in rows:
                    rows[m].append(float(np.mean(fs[m])))
        res[setting] = {m: {"mean": round(float(np.mean(x)), 2), "per_fold_seed": [round(y, 2) for y in x]} for m, x in rows.items()}
        print(setting, {m: res[setting][m]["mean"] for m in rows}, flush=True)
    out = ROOT / "experiments/audit/feature_learnability.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, **res}, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
