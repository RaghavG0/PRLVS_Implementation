# Proposed corrected architecture, experimental plan and staged implementation

Status: **approved and implemented** (2026-12-20). Results: `experiments.md`. Added after approval: a label-free learning-rate study (lr 1e-4) for all three models.

## 1. Corrected baseline (faithful PRLVS)

Keep what is already correct (environment, two LSTM actor-critics, A2C losses, alternation). Change:

| Area | Change | Basis |
|---|---|---|
| Evaluation | K key frames → frame scores (1 at key frames, 0 elsewhere, upsampled via `picks`) → KTS shot scores → 0/1 knapsack at 15% of `n_frames` → F vs each `user_summary`, **max** (SumMe). Plus Kendall τ / Spearman ρ vs `gtscore` | Paper §4.2, §4.5 "following [8, 19]"; community protocol |
| Model selection | Report the **final epoch** (300); no test-set checkpoint selection | Removes leakage |
| Test-time rollout | Greedy actions, initial K frames from a fixed per-video seed; report the mean over 5 fixed init seeds | Paper unspecified; makes eval deterministic |
| r_vr | Default: DR-DSN reading (all frames to nearest selected frame); option: repo's literal reading | Paper Eq. 4 ambiguous, cites [10] |
| r_h | Default: log-domain (documented); option: literal Eq. 7 | Eq. 7 literal is ~1e-10 |
| τ_l | Default N/50 (§3.1); option 5 (§4.3) | Paper inconsistent |
| Alternation | Switch + freeze **before** the rollout | Algorithm 1 |
| Config | YAML per configuration, loaded by scripts; config + git hash saved with every result | Reproducibility |

## 2. Experimental plan (SumMe)

- **Splits:** (a) primary: 5 disjoint folds from a committed seeded permutation (every video is tested exactly
  once: true 5-fold CV); (b) secondary: the public 5 random 80/20 splits (PGL-SUM `summe_splits.json`) for
  comparability with literature. Same splits for every configuration.
- **Seeds:** 3 training seeds (0, 1, 2), fixed before any run. No seed or fold selection.
- **Configurations:** random baseline; PRLVS baseline; PRLVS + self-attention (Option A); optionally
  PRLVS + video cross-attention (Option B) and PRLVS-f (flat ablation).
- **Report:** per-fold F, τ, ρ; mean ± std over folds (and over seeds); training and evaluation wall time;
  saved per-video predictions; paired fold×seed differences vs baseline with a Wilcoxon signed-rank test,
  stating that n = 15 pairs gives low power.

## 3. Effort and compute estimate

Measured: existing trainer ≈ 3.3 s per epoch on 4 CPU cores (20 training videos, T = 50).

| Run | Cost (CPU, this container) |
|---|---|
| One configuration, one seed, 5 folds × 300 epochs | ≈ 1.4 h (vectorised rewards should cut this) |
| Baseline + attention A, 3 seeds, primary splits | ≈ 8–9 h, parallelisable across 4 cores to ≈ 3 h |
| Add secondary splits or Option B / PRLVS-f | +≈ 3 h each |

No GPU is required. Runs execute in this cloud container in the background; results are committed as JSON.

## 4. Staged GitHub plan (branch `claude/project-thread-72vvxp`, `main` untouched)

| # | Commit | Content | Gate |
|---|---|---|---|
| 1 | `docs: audit PRLVS paper and existing implementation` | This audit | **Owner review** |
| 2 | `refactor: clean project structure and configuration` | YAML configs, remove dead code/deps, data README, logging | Tests pass |
| 3 | `feat: reproduce SumMe evaluation protocol` | KTS + knapsack + max-F + τ/ρ, random baseline, split files | Unit tests on hand-built cases |
| 4 | `fix: correct original PRLVS architecture` | Rewards, alternation order, deterministic eval, final-epoch reporting | Tests + 5-epoch smoke run |
| 5 | `test: add model and training pipeline tests` | Shapes, losses, gradients, optimiser step, checkpoint round-trip, CV splits | All green |
| 6 | `test: add verified baseline experiments` | Full baseline CV + random baseline results | Results committed |
| 7 | `feat: implement temporal attention extension` | Separate config/module, tests | Tests pass |
| 8 | `test: add attention experiments` | Same protocol, comparison table and plots | Results committed |
| 9 | `docs: document methodology results and limitations` | README, architecture, methodology, experiments, limitations, interview prep, resume points | Owner review |

One PR to `main` collects these commits; the owner merges.
