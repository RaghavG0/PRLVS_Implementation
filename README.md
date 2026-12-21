# PRLVS: Progressive Reinforcement Learning for Video Summarization (reproduction)

A PyTorch reproduction of **PRLVS** (G. Wang, X. Wu, J. Yan, *Progressive reinforcement learning for video
summarization*, Information Sciences 655, 2024) on the SumMe benchmark, with two separately evaluated
temporal-attention extensions.

The agent keeps a 10-frame summary of a video and improves it one edit at a time. A **horizontal policy**
picks which key frame to edit; a **vertical policy** moves it left or right by a large or small step. Both are
LSTM actor-critics trained with **A2C** on an unsupervised reward (diversity + representativeness for the
vertical policy, an information term for the horizontal one), alternating every 10 episodes.

## What this repository contains

- A faithful implementation of the paper's MDP, rewards, dual-policy A2C and alternating training, with
  every ambiguous or unspecified detail documented ([methodology](docs/methodology.md)).
- The standard SumMe evaluation: KTS shots, 15% knapsack, F-score with the maximum over annotators, plus
  Kendall τ / Spearman ρ.
- 5-fold cross-validation (disjoint folds, committed split file), 3 seeds, final-epoch reporting with no
  test-set model selection, and random baselines under the same protocol.
- Two extensions that are **not in the paper**, each in its own config: temporal self-attention over the selected
  frames, and cross-attention from the selected frames to the whole video ([architecture](docs/architecture.md)).
- 46 unit and integration tests.

## Results

<!-- RESULTS -->
SumMe, 5 disjoint folds × 3 seeds, final-epoch models, F-score (%) with the maximum over annotators. Every
model and both random baselines use the same splits, metric and test-time starting summaries. Full tables,
paired statistics and plots: [docs/experiments.md](docs/experiments.md).

| Model | Paper settings (lr 1e-5) | lr 1e-4 (not a paper setting) |
|---|---:|---:|
| PRLVS (baseline) | 36.00 ± 4.82 | 35.67 ± 4.73 |
| PRLVS + self-attention (not in paper) | 34.76 ± 4.16 | 35.97 ± 4.27 |
| PRLVS + cross-attention (not in paper) | 35.58 ± 5.47 | 35.22 ± 3.68 |
| Random key frames (the starting summaries, no edits) | 35.69 ± 5.33 | 35.69 ± 5.33 |
| Random frame scores | 40.82 ± 7.74 | 40.82 ± 7.74 |

± is the standard deviation across folds; across seeds it is 0.4–0.65. The paper reports 46.3 on SumMe.

**This reproduction does not reach the paper's number, and no model beats its own random starting point.**
Baseline vs random key frames: +0.31 F (95% CI [−0.54, +1.16]) at lr 1e-5 and −0.02 F (CI [−0.78, +0.74]) at
lr 1e-4. Neither attention variant differs from the baseline at lr 1e-4 (CIs include 0); at lr 1e-5
self-attention is 1.24 F lower. Test-time analysis shows why: the trained policies change only 2–3 of the 10
starting frames, and the training-reward increase comes from episodes ending early less often, not from better
summaries. The paper leaves several details unspecified (see [limitations](docs/limitations.md)), so part of
the gap may come from those choices.
<!-- /RESULTS -->

## Repository structure

```
configs/            prlvs_baseline.yaml, prlvs_self_attention.yaml, prlvs_cross_attention.yaml
data/README.md      how to obtain the SumMe feature file (not committed)
splits/             summe_5fold.json (5 disjoint folds, seed 42)
src/
  config.py         dataclass config + YAML loader
  data/             h5 loader, split generation
  models/           LSTM / self-attention / cross-attention encoders, horizontal & vertical actor-critics
  rl/               environment, rewards, rollout, A2C trainer
  evaluation/       keyshot protocol (knapsack, F-score, τ/ρ), model evaluation
  experiment.py     train + evaluate one (config, fold, seed)
scripts/            train.py, run_cross_validation.py, random_baseline.py, make_report.py,
                    analyze_policy.py, make_splits.py, phase0_diagnostics.py
tests/              pytest suite
experiments/        results/ (per-run JSON, summary) and plots/
docs/               paper analysis, audit, methodology, architecture, experiments, limitations,
                    interview preparation, resume points
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# get data/eccv16_dataset_summe_google_pool5.h5 as described in data/README.md
pytest -q
```

CPU is enough. One run (one fold, 300 epochs) takes about 18–25 minutes on one CPU core.

## Usage

```bash
# one fold, one seed
python scripts/train.py --config configs/prlvs_baseline.yaml --fold 0 --seed 0

# full cross-validation (5 folds x 3 seeds), 4 runs in parallel
python scripts/run_cross_validation.py \
    --config configs/prlvs_baseline.yaml configs/prlvs_self_attention.yaml configs/prlvs_cross_attention.yaml \
    --seeds 0 1 2 --workers 4

# random baselines, tables, plots, statistics
python scripts/random_baseline.py
python scripts/make_report.py
python scripts/analyze_policy.py
```

Each run writes `experiments/results/<config>/seed<s>/fold<k>.json` (config, git commit, training history,
per-video key frames and metrics, timings) and a checkpoint under `checkpoints/` (git-ignored).

## Documentation

| Document | Content |
|---|---|
| [paper_analysis.md](docs/paper_analysis.md) | The paper as a specification, with ambiguities flagged |
| [repository_audit.md](docs/repository_audit.md) | Audit of the original code (commit `968f6e1`) |
| [implementation_comparison.md](docs/implementation_comparison.md) | Paper-to-code mapping at audit time |
| [temporal_attention_audit.md](docs/temporal_attention_audit.md) | Why the attention extension had to be built from scratch |
| [methodology.md](docs/methodology.md) | Exactly what the code does and why |
| [architecture.md](docs/architecture.md) | Diagrams, tensor shapes, parameter counts |
| [experiments.md](docs/experiments.md) | Protocol, results, analysis |
| [limitations.md](docs/limitations.md) | What this reproduction does not show |
| [interview_preparation.md](docs/interview_preparation.md) | Q&A for explaining the project |

## Limitations

SumMe has 25 videos, so fold-to-fold variance is large and statistical power is low; random summaries already
score about 40% F under the standard protocol. Several paper details are unspecified or ambiguous and were
filled by documented decisions. Only SumMe was reproduced. See [limitations.md](docs/limitations.md).

## Reference

```
@article{wang2024prlvs,
  title   = {Progressive reinforcement learning for video summarization},
  author  = {Wang, Guolong and Wu, Xun and Yan, Junchi},
  journal = {Information Sciences},
  volume  = {655},
  pages   = {119888},
  year    = {2024},
  doi     = {10.1016/j.ins.2023.119888}
}
```
