"""Aggregate per-fold JSON results into tables, statistics and plots.

    python scripts/make_report.py

Writes experiments/results/summary_<tag>.{json,md} and experiments/plots/<tag>/*.png,
where <tag> is "paper" or the --prefix without its trailing underscore. Only configurations with all requested folds and seeds
are reported; missing runs are listed, never filled in.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

MODELS = {
    "prlvs_baseline": ("PRLVS (baseline)", "#257de0"),
    "prlvs_self_attention": ("PRLVS + self-attention", "#f47230"),
    "prlvs_cross_attention": ("PRLVS + cross-attention", "#00b894"),
}
RANDOMS = {"random_keyframes": "Random key frames", "random_scores": "Random frame scores"}
GRAY, TEXT, TEXT2 = "#8c8c8c", "#191919", "#666666"


def load(results: Path, name: str, seeds, folds):
    grid, missing = {}, []
    for s in seeds:
        for k in folds:
            p = results / name / f"seed{s}" / f"fold{k}.json"
            if p.exists():
                grid[(s, k)] = json.loads(p.read_text())
            else:
                missing.append(str(p))
    return grid, missing


def metric(grid, seeds, folds, key):
    return np.array([[grid[(s, k)][key] for k in folds] for s in seeds])  # (S, F)


def describe(f: np.ndarray) -> dict:
    return {
        "mean": float(f.mean()),
        "std_across_folds": float(f.mean(0).std(ddof=1)),  # fold scores averaged over seeds
        "std_across_seeds": float(f.mean(1).std(ddof=1)) if f.shape[0] > 1 else float("nan"),
        "per_fold_mean_over_seeds": f.mean(0).round(3).tolist(),
        "per_seed_mean_over_folds": f.mean(1).round(3).tolist(),
        "min_run": float(f.min()),
        "max_run": float(f.max()),
    }


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """a - b on matched (seed, fold) runs, plus the fold-level test on seed-averaged scores."""
    d = (a - b).ravel()
    dfold = (a.mean(0) - b.mean(0))
    out = {"mean_diff": float(d.mean()), "n_runs": int(d.size), "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}
    out["wilcoxon_runs_p"] = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    out["wilcoxon_folds_p"] = float(stats.wilcoxon(dfold).pvalue) if np.any(dfold != 0) else 1.0
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, d.size).mean() for _ in range(10000)]
    out["bootstrap95_runs"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results")
    ap.add_argument("--plots", default="experiments/plots")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--prefix", default="", help="config-name prefix, e.g. 'lrstudy_' for the learning-rate study")
    ap.add_argument("--title", default="paper settings (lr 1e-5)")
    a = ap.parse_args()
    global MODELS
    if a.prefix:
        MODELS = {a.prefix + k: v for k, v in MODELS.items()}
    tag = a.prefix.rstrip("_") or "paper"
    results, plots = Path(a.results), Path(a.plots) / tag
    plots.mkdir(parents=True, exist_ok=True)
    seeds, folds = a.seeds, a.folds

    summary, fs, complete = {"seeds": seeds, "folds": folds, "models": {}, "random": {}, "comparisons": {}, "missing": {}}, {}, []
    for name in MODELS:
        grid, missing = load(results, name, seeds, folds)
        if missing:
            summary["missing"][name] = missing
            continue
        complete.append(name)
        f = metric(grid, seeds, folds, "f_score")
        fs[name] = f
        summary["models"][name] = {
            "f_score": describe(f),
            "kendall_tau": float(metric(grid, seeds, folds, "kendall_tau").mean()),
            "spearman_rho": float(metric(grid, seeds, folds, "spearman_rho").mean()),
            "train_minutes_per_run": float(metric(grid, seeds, folds, "train_seconds").mean() / 60),
            "eval_seconds_per_fold": float(metric(grid, seeds, folds, "eval_seconds").mean()),
            "n_parameters": int(grid[(seeds[0], folds[0])]["n_parameters"]),
            "git_commit": sorted({g["git_commit"] for g in grid.values()}),
            "per_run_f": f.round(3).tolist(),
        }
    for name in RANDOMS:
        grid, missing = load(results, name, [0], folds)
        if missing:
            summary["missing"][name] = missing
            continue
        f = np.repeat(metric(grid, [0], folds, "f_score"), len(seeds), axis=0)  # same fold scores for every seed
        fs[name] = f
        summary["random"][name] = {
            "f_score_mean": float(f[0].mean()),
            "std_across_folds": float(f[0].std(ddof=1)),
            "per_fold": f[0].round(3).tolist(),
            "kendall_tau": float(metric(grid, [0], folds, "kendall_tau").mean()),
            "spearman_rho": float(metric(grid, [0], folds, "spearman_rho").mean()),
        }
    for name in complete:
        if "random_keyframes" in fs:
            summary["comparisons"][f"{name} vs random_keyframes"] = paired(fs[name], fs["random_keyframes"])
        base = a.prefix + "prlvs_baseline"
        if name != base and base in fs:
            summary["comparisons"][f"{name} vs {base}"] = paired(fs[name], fs[base])
    summary["setting"] = a.title
    (results / f"summary_{tag}.json").write_text(json.dumps(summary, indent=1))

    # ---- markdown --------------------------------------------------------
    lines = [f"# Results summary: {a.title} (generated by scripts/make_report.py)", "",
             f"SumMe, 5 disjoint folds, seeds {seeds}, final-epoch models, F = max over annotators (%).", ""]
    if complete:
        hdr = "| Metric | " + " | ".join(MODELS[n][0] for n in complete) + " |"
        lines += [hdr, "|---|" + "---:|" * len(complete)]
        m = summary["models"]
        rows = [
            ("Mean F-score", lambda n: f"{m[n]['f_score']['mean']:.2f}"),
            ("Std across folds", lambda n: f"{m[n]['f_score']['std_across_folds']:.2f}"),
            ("Std across seeds", lambda n: f"{m[n]['f_score']['std_across_seeds']:.2f}"),
            ("Kendall τ", lambda n: f"{m[n]['kendall_tau']:.3f}"),
            ("Spearman ρ", lambda n: f"{m[n]['spearman_rho']:.3f}"),
            ("Training time per fold (min, 1 CPU thread)", lambda n: f"{m[n]['train_minutes_per_run']:.1f}"),
            ("Evaluation time per fold (s)", lambda n: f"{m[n]['eval_seconds_per_fold']:.1f}"),
            ("Parameters", lambda n: f"{m[n]['n_parameters']:,}"),
        ]
        lines += [f"| {r} | " + " | ".join(fn(n) for n in complete) + " |" for r, fn in rows]
        lines += ["", "Per-fold F (mean over seeds):", "", "| Model | " + " | ".join(f"Fold {k}" for k in folds) + " |", "|---|" + "---:|" * len(folds)]
        for n in complete:
            lines.append(f"| {MODELS[n][0]} | " + " | ".join(f"{x:.2f}" for x in summary['models'][n]['f_score']['per_fold_mean_over_seeds']) + " |")
        for n, lab in RANDOMS.items():
            if n in summary["random"]:
                lines.append(f"| {lab} | " + " | ".join(f"{x:.2f}" for x in summary['random'][n]['per_fold']) + " |")
    lines += ["", "Random baselines (same protocol, same initial summaries):", ""]
    for n, lab in RANDOMS.items():
        if n in summary["random"]:
            r = summary["random"][n]
            lines.append(f"- {lab}: F = {r['f_score_mean']:.2f} (std across folds {r['std_across_folds']:.2f}), τ = {r['kendall_tau']:.3f}, ρ = {r['spearman_rho']:.3f}")
    lines += ["", "Paired comparisons (difference in F, percentage points):", "",
              "| Comparison | Mean diff | Wins/losses (15 runs) | Bootstrap 95% CI | Wilcoxon p (15 runs) | Wilcoxon p (5 folds) |", "|---|---:|---:|---:|---:|---:|"]
    for k, c in summary["comparisons"].items():
        lines.append(f"| {k} | {c['mean_diff']:+.2f} | {c['wins']}/{c['losses']} | [{c['bootstrap95_runs'][0]:+.2f}, {c['bootstrap95_runs'][1]:+.2f}] | {c['wilcoxon_runs_p']:.3f} | {c['wilcoxon_folds_p']:.3f} |")
    lines += ["", "Note: the 15 runs are not independent (3 seeds share each fold's test videos). With 5 folds the smallest possible two-sided Wilcoxon p is 0.0625."]
    if summary["missing"]:
        lines += ["", "Missing runs (not reported):", ""] + [f"- {n}: {len(v)} runs" for n, v in summary["missing"].items()]
    (results / f"summary_{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if not complete:
        return
    labels = [MODELS[n][0] for n in complete]
    colors = [MODELS[n][1] for n in complete]

    # per-fold grouped bars
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    width = 0.8 / (len(complete) + 1)
    x = np.arange(len(folds))
    for i, n in enumerate(complete):
        f = fs[n]
        ax.bar(x + i * width, f.mean(0), width * 0.92, color=colors[i], label=labels[i],
               yerr=[f.mean(0) - f.min(0), f.max(0) - f.mean(0)], error_kw={"ecolor": TEXT2, "elinewidth": 0.8, "capsize": 2})
    if "random_keyframes" in fs:
        ax.bar(x + len(complete) * width, fs["random_keyframes"][0], width * 0.92, color=GRAY, label="Random key frames")
    ax.set_xticks(x + width * len(complete) / 2, [f"Fold {k}" for k in folds])
    ax.set_ylabel("F-score (%)", color=TEXT2)
    ax.set_title("SumMe F-score per fold (bar = mean over 3 seeds, whisker = seed min–max)", fontsize=10, color=TEXT, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.1))
    fig.tight_layout()
    fig.savefig(plots / "per_fold_fscore.png")
    plt.close(fig)

    # mean +- std across folds, plus random reference lines
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    for i, n in enumerate(complete):
        d = summary["models"][n]["f_score"]
        ax.errorbar(i, d["mean"], yerr=d["std_across_folds"], fmt="o", ms=8, color=colors[i], ecolor=colors[i], capsize=4, lw=2)
        ax.annotate(f"{d['mean']:.1f}", (i, d["mean"]), xytext=(10, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    for n, ls in (("random_keyframes", "--"), ("random_scores", ":")):
        if n in summary["random"]:
            yv = summary["random"][n]["f_score_mean"]
            ax.axhline(yv, color=GRAY, ls=ls, lw=1.2)
            # label in the right margin so it never sits on a marker or the title
            ax.annotate(f"{RANDOMS[n]}\n{yv:.1f}", (1.01, yv), xycoords=("axes fraction", "data"),
                        fontsize=8, color=TEXT2, ha="left", va="center", annotation_clip=False)
    ax.set_xticks(range(len(complete)), labels, fontsize=9)
    ax.set_xlim(-0.5, len(complete) - 0.5)
    ax.set_ylabel("F-score (%)", color=TEXT2)
    ax.set_title("Mean F-score ± std across folds", fontsize=10, color=TEXT, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(plots / "mean_fscore.png")
    plt.close(fig)

    # variability
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=150)
    xs = np.arange(len(complete))
    acrossf = [summary["models"][n]["f_score"]["std_across_folds"] for n in complete]
    acrosss = [summary["models"][n]["f_score"]["std_across_seeds"] for n in complete]
    ax.bar(xs - 0.18, acrossf, 0.34, color=colors, label="Std across folds")
    ax.bar(xs + 0.18, acrosss, 0.34, color=colors, alpha=0.45, hatch="//", edgecolor="white", label="Std across seeds")
    for i in range(len(complete)):
        ax.annotate(f"{acrossf[i]:.2f}", (xs[i] - 0.18, acrossf[i]), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        ax.annotate(f"{acrosss[i]:.2f}", (xs[i] + 0.18, acrosss[i]), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(xs, labels, fontsize=9)
    ax.set_ylabel("Std of F-score (pp)", color=TEXT2)
    ax.set_title("Variability: solid = across folds, hatched = across seeds", fontsize=10, color=TEXT, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(plots / "variance.png")
    plt.close(fig)

    # training curves: mean training reward of the vertical policy (label-free), 10-epoch moving average
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=150)
    for i, n in enumerate(complete):
        grid, _ = load(results, n, seeds, folds)
        for ax, key in ((axes[0], "mean_r_v"), (axes[1], "episode_len")):
            curve = np.mean([[h[key] for h in g["history"]] for g in grid.values()], axis=0)
            smooth = np.convolve(curve, np.ones(10) / 10, mode="valid")
            ax.plot(np.arange(10, len(curve) + 1), smooth, color=colors[i], lw=2, label=labels[i])
    axes[0].set_title("Training r_v per step (mean of 15 runs)", fontsize=10, color=TEXT, loc="left")
    axes[1].set_title("Training episode length (steps)", fontsize=10, color=TEXT, loc="left")
    for ax in axes:
        ax.set_xlabel("epoch", color=TEXT2)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(plots / "training_curves.png")
    plt.close(fig)

    # time
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), dpi=150)
    for ax, key, lab in ((axes[0], "train_minutes_per_run", "Training per fold (min)"), (axes[1], "eval_seconds_per_fold", "Evaluation per fold (s)")):
        vals = [summary["models"][n][key] for n in complete]
        ax.bar(range(len(complete)), vals, 0.6, color=colors)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.1f}", (i, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(complete)), [l.replace("PRLVS + ", "+ ") for l in labels], fontsize=8)
        ax.set_title(lab, fontsize=10, color=TEXT, loc="left")
        style(ax)
    fig.tight_layout()
    fig.savefig(plots / "time.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
