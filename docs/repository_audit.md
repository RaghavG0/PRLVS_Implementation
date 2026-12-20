# Repository audit (Phase 0)

Audited commit: `968f6e1` on `main` ("upated PRLVS implementation"), 2026-04-25.
Audit date: 2026-12-20. No source file was modified for this audit. The only additions are the docs in
`docs/` and the read-only diagnostic script `scripts/phase0_diagnostics.py`.

## 1. Git state and recovery point

| Item | Finding |
|---|---|
| Branches on GitHub | `main` only |
| History | 2 commits: `b7c7d7c` "Initial PRLVS implementation" and `968f6e1` (18-line change to `trainer.py`, `train.py`, `requirements.txt`) |
| Uncommitted changes | None (clean clone) |
| Pull requests | None |
| Visibility | **Public** |
| Recovery point | `main` is untouched; all work happens on branch `claude/project-thread-72vvxp`. `main` stays at `968f6e1`. |

## 2. Repository structure

```
.gitignore
requirements.txt
configs/default.yaml        # not read by any code
train.py                    # CLI entry point (argparse), training + "evaluation" loop
src/__init__.py
src/dataset.py              # h5 loader + random 5-fold split
src/environment.py          # VideoSumEnv: K-frame state, 4 moves, keep-order termination
src/policies.py             # HorizontalPolicy, VerticalPolicy (separate LSTM actor-critics)
src/rewards.py              # r_vd, r_vr, r_v, r_h
src/trainer.py              # PRLVSTrainer: rollout, alternation, A2C losses, greedy inference
src/evaluate.py             # frame-level F-score against gtsummary
src/feature_extractor.py    # EMPTY (0 bytes)
```

Not present: README, tests, data setup instructions, split files, notebooks, result files, plots,
checkpoints, logs, any attention module, any cross-validation driver, any TVSum-specific evaluation.

## 3. Current architecture (as executed)

`train.py` → `PRLVSTrainer.train_epoch` → for each training video (B = 1):

1. `VideoSumEnv.reset()`: K=10 random sorted frame indices from the **2 fps sub-sampled** feature sequence.
2. For up to T=50 steps: `HorizontalPolicy` (LSTM 1024→256 over the K selected features, per-frame linear
   logit, softmax over K; critic on final hidden state) samples `a_h`; `VerticalPolicy` (its own LSTM, reads
   the hidden state at position `a_h`, 4-way softmax; critic on same hidden state) samples `a_v`.
3. `env.step`: computes `r_h = Σ log p_t − Σ log p_{t−1}`; moves the anchor by ±N/50 or ±1; if the move breaks
   the order, the move is *not* committed, `r_v = 0`, episode ends; else `r_v = 0.5 r_vd + 0.5 r_vr`.
4. `update`: every 10 videos switch the active policy; discounted returns with value bootstrap; loss =
   actor + critic of the active policy; Adam(lr 1e-5, wd 1e-5); grad-clip 1.0.
5. Every 10 epochs: `evaluate_fscore` on the fold's test videos; save checkpoint if this test F-score is the
   best so far.

So the code **does implement a dual-policy (horizontal + vertical) A2C with LSTM encoders**, structurally
matching the paper. The problems are in rewards, evaluation and protocol (below).

## 4. Correctly implemented (verified by reading and by running)

- Action space: 4 vertical moves with τ_s = 1 and τ_l = N/50 (one of the paper's two conflicting values).
- Hierarchical decision: π_h over K anchors, π_v conditioned on a_h (via the anchor's LSTM hidden state).
- Separate critics V_h(s) and V_v(s, a_h).
- Keep-order termination (Eq. 15).
- Diversity reward including the "|g(i) − g(j)| > 2 → 1" rule (Eq. 3, literal).
- Discounted n-step returns with bootstrap (Eq. 8), A2C actor and critic losses (Eq. 9–12).
- Alternating training every E_c = 10 updates with the inactive policy frozen (Algorithm 1 reading).
- Hyper-parameters K=10, hidden 256, lr 1e-5, wd 1e-5, B=1, 300 epochs (§4.3).
- Training runs end to end on CPU and parameters of both policies change (measured, §6).

## 5. Incorrect, suspicious or missing

Severity: **[Critical]** invalidates reported numbers, **[Major]** changes results materially,
**[Minor]** code quality.

### Evaluation and protocol

1. **[Critical] Non-standard F-score.** `evaluate.py` compares K=10 selected *sub-sampled* frames with the
   binary `gtsummary` at 2 fps. The SumMe protocol used by the paper's comparisons converts the output to
   KTS shots, selects shots under a 15% length budget with knapsack, and computes F against each of the
   15–18 human `user_summary` vectors at the original frame rate, taking the maximum. The repo ignores
   `change_points`, `n_frame_per_seg`, `picks` and `user_summary`, all of which are in the h5 file. Measured:
   random key frames score **4.5%** under the repo metric vs. **35.6–40.8%** under the standard protocol
   (§6). Numbers from this metric are not comparable to the paper or to any published SumMe result.
2. **[Critical] Model selection on the test set.** `train.py` evaluates on the test fold every 10 epochs and
   keeps the checkpoint with the best *test* F-score, and prints that maximum as the result. That is test-set
   leakage and inflates the reported number.
3. **[Critical] No cross-validation driver.** `train.py` runs one fold. There is no script that runs all 5
   folds or aggregates mean/std. Nothing in the repo can produce a "5-fold mean".
4. **[Major] Non-deterministic evaluation.** Inference starts from `np.random.choice` K frames (global numpy
   RNG). Repeated evaluation of the same model on the same test fold gave 8.47, 6.48, 5.06, 2.35, 3.89 (§6).
5. **[Major] Split protocol not as stated.** `dataset.py` says "Paper protocol: 5-fold cross validation". The
   paper does not state this (see `paper_analysis.md` §8). The implemented split is a seeded permutation into
   5 disjoint folds (5 test videos each), which is a defensible choice but differs from the common
   5-random-80/20-splits convention (for example the public splits distributed with PGL-SUM, whose 5 test
   sets cover only 18 of the 25 videos).
6. **[Major] No rank-correlation metrics** (Kendall τ, Spearman ρ), which the paper reports.

### Rewards

7. **[Major] r_vd is almost constant.** With the literal "|g(i)−g(j)| > 2 → 1" rule, random summaries get
   r_vd = 0.983 ± 0.021 (§6). Faithful to the text, but the signal is weak; must be documented.
8. **[Major] r_vr interpretation rewards redundancy.** `compute_representativeness_reward` uses
   `exp(−mean_i min_{j≠i} ||x_i − x_j||)` over the K selected frames, which is highest when selected frames
   are near-duplicates. The paper's Eq. 4 is ambiguous; the DR-DSN definition it cites
   (`exp(−mean over all N frames of distance to nearest selected frame)`) is the only reading consistent with
   "representativeness". See `paper_analysis.md` §5.1.
9. **[Major] r_h uses log-space without saying so.** `compute_rh` returns `log I_t − log I_{t−1}`, not
   `I_t − I_{t−1}` (Eq. 7). Reasonable numerically (Eq. 7 literal is ~1e-10), but it is a silent deviation.
   Measured mean r_h ≈ −2.4e-5 per step during the first epoch.
10. **[Minor]** Rewards use Python double loops over K² pairs with `.item()` calls; slow but correct.

### Training loop

11. **[Major] Policy switch is triggered after the rollout.** `_maybe_switch()` runs inside `update()`, after
    the episode was collected under the previous mode, and `requires_grad` is toggled after the forward
    pass. Because the two policies share no parameters and the loss only contains the active policy's terms,
    this does not leak gradients, but the "freeze" is effectively a no-op and the code reads as if it does
    something it does not.
12. **[Minor]** Episodes frequently terminate after 1–6 steps because a move crosses a neighbour (measured
    episode lengths in one epoch: 1–50, median ≈ 16). Faithful to Eq. 15; worth monitoring.
13. **[Minor]** γ = 0.99 and T = 50 are not in the paper; they must be documented as engineering choices.
14. **[Minor]** τ_l = N/50 follows §3.1; §4.3 says 5 steps. Should be a config option.

### Engineering

15. **[Minor]** `configs/default.yaml` is never loaded; all settings come from argparse defaults.
16. **[Minor]** `src/feature_extractor.py` is empty; no feature extraction code or provenance docs. Features
    come from the public `eccv16_dataset_summe_google_pool5.h5` (Zhou et al. / Zhang et al.), which already
    contains L2-normalised GoogLeNet pool5 features at 2 fps.
17. **[Minor]** `requirements.txt` includes unused `wandb`, `opencv-python` (pinned), `pandas`, `jupyter`,
    `matplotlib`; nothing pins `torch`.
18. **[Minor]** No seeding of evaluation, no `torch.use_deterministic_algorithms`, no per-fold result files,
    no saved predictions, no logging to disk.
19. **[Minor]** `VideoSumEnv.fps_used` and `frames_to_timestamps` are unused.
20. **[Minor]** No tests.

## 6. Measured diagnostics

Command (CPU, 4 cores, PyTorch 2.16, seed 0):

```
python scripts/phase0_diagnostics.py --h5 data/eccv16_dataset_summe_google_pool5.h5
```

Output (verbatim):

```
== Random-summary diagnostics (20 trials x all videos, K=10)
repo_metric_randomK                mean=  4.4598 std=  6.6344 min=  0.0000 max= 40.0000
std_uniform_random_scores          mean= 40.8069 std= 15.4887 min=  0.0000 max= 77.7409
std_randomK_to_shots               mean= 35.5571 std= 15.2353 min=  0.0000 max= 81.3345
r_vd                               mean=  0.9833 std=  0.0208 min=  0.8911 max=  1.0000
r_vr                               mean=  0.5660 std=  0.0928 min=  0.3878 max=  0.8471

== One training epoch of the existing trainer (fold 0, CPU)
train videos=20 test videos=5 epoch_seconds=3.26
epoch info: {'avg_loss': 59.345921445381826, 'avg_r_v': 0.6099179509604354, 'avg_r_h': -2.417401047576578e-05, 'mode': 'vertical'}
episode lengths: [50, 6, 29, 1, 17, 21, 24, 45, 2, 16, 4, 10, 4, 46, 4, 5, 20, 1, 50, 50]
L1 parameter change: horizontal=94.677 vertical=80.455
repo metric on fold-0 test set, 5 repeated evaluations: [8.47, 6.48, 5.06, 2.35, 3.89]
```

Rows: `repo_metric_*` = the repo's `evaluate.py` metric; `std_*` = standard SumMe protocol (KTS shots, 15%
knapsack, max F over users), implemented in the script. The std column is across individual
(video, trial) pairs, not across runs.

What this establishes:

- Under the standard protocol, **random** summaries score ≈ 40.8% (random frame scores) and ≈ 35.6% (random
  K key frames → shots). Any SumMe number must be read against this floor.
- Under the repo's metric, random key frames score ≈ 4.5%, and a 1-epoch model scores 2–8% depending on the
  random initial frames. The repo's metric and the standard metric differ by an order of magnitude.
- **The resume figures (37.76%, 41.2%) cannot have come from this repository's evaluation code**, and 37.76%
  would be *below* the random floor of the standard protocol. As the owner has stated, they are not treated as
  results anywhere in this project.
- Full training cost of the existing code: ~3.3 s/epoch → ~17 min per fold for 300 epochs → ~1.4 h for 5
  folds, per configuration and seed, on this 4-core CPU. No GPU is needed for SumMe.

## 7. Existing experiment limitations

- No results, logs, checkpoints or plots exist in the repository or its history.
- No temporal self-attention code exists anywhere in the history (see `temporal_attention_audit.md`).
- The only possible "result" the code can print is the max test-fold F-score over training (leaky) on a
  non-standard metric for a single fold.

## 8. Recommended changes (in order)

1. Implement the standard SumMe evaluation (KTS + knapsack 15% + max-over-users F, Kendall τ, Spearman ρ)
   with unit tests, and a random baseline under the same code.
2. Replace test-set model selection with a fixed rule (report the final epoch; optionally a validation split
   carved from the training videos only).
3. Deterministic evaluation: fixed seed for the initial summary (or evenly spaced initialisation), greedy
   actions, and report mean over a fixed set of initialisation seeds.
4. Commit fixed split files (5 disjoint folds + the public 5 random splits) and a CV driver writing per-fold
   JSON (predictions, F, τ, ρ, timings, config, seed, git hash).
5. Make reward interpretations explicit, configurable and documented (r_vr: DR-DSN vs. literal; r_h: log vs
   literal; τ_l: N/50 vs 5).
6. Move the policy switch/freeze before the rollout so the code does what it says.
7. Load configs from YAML (one file per model configuration), remove unused deps and dead code, add tests.
8. Only then: implement the attention variant as a separate configuration and evaluate it with the identical
   protocol, splits and seeds.
