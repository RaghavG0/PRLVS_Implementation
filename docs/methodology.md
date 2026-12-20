# Methodology

This page states exactly what the code does and where each choice comes from. Tags:
**[Paper]** stated in Wang et al. (2024); **[Decision]** an engineering decision because the paper is silent
or ambiguous (see `paper_analysis.md` for the ambiguity itself).

## 1. Data

- SumMe, 25 videos, public `eccv16_dataset_summe_google_pool5.h5`: GoogLeNet pool5 features (1024-d,
  L2-normalised) at 2 fps, i.e. one feature per 15 original frames. **[Paper §4.3]** GoogLeNet 1024-d.
- After sub-sampling a video has N = 64 … 649 steps (median 293).
- TVSum, OVP and YouTube are not used (out of scope).

## 2. Markov decision process

| Element | Implementation | Source |
|---|---|---|
| State s_t | Features of the K = 10 selected frames in temporal order, shape (1, 10, 1024). The attention variants also see the frames' indices g(j); cross-attention also sees all N frames | **[Paper §3.1]**; extensions are **[Decision]** |
| Initial state | K distinct random frames, sorted | **[Paper §3.2]** |
| a_h | Categorical over the K selected frames (anchor) | **[Paper Eq. 1]** |
| a_v | Categorical over {left −τ_l, right +τ_l, left −1, right +1} | **[Paper Eq. 2]** |
| τ_l | max(1, ⌊N/50⌋) with N the number of sub-sampled steps (≈ 6 for a median video, close to §4.3's "five steps") | **[Paper §3.1]**; using sub-sampled N is a **[Decision]** |
| Transition | Anchor index moves, clipped to [0, N−1] | **[Paper §3.1]** |
| Termination | If the move makes the indices not strictly increasing (order broken or a duplicate), the episode ends, the move is discarded and r_v = 0 | **[Paper Eq. 15]**; discard + zero reward is a **[Decision]** |
| Horizon T | 50 steps | **[Decision]** (paper gives no value) |
| Discount γ | 0.99 | **[Decision]** (paper gives no value) |

## 3. Rewards

- **r_vd (Eq. 3)**: mean over ordered pairs i ≠ j of `1 − cos(x_i, x_j)`, with the pair term set to 1 when
  |g(i) − g(j)| > 2. **[Paper]**, literal.
- **r_vr (Eq. 4)**: `exp(−mean_{t=1..N} min_j ||x_t − x_sel_j||₂)`: each frame of the video is assigned to its
  nearest selected frame ("cluster centre"). **[Decision]**: this is the DR-DSN definition the paper cites [10];
  the literal Eq. 4 is either constant (if j = i is allowed) or rewards near-duplicate selections (if j ≠ i,
  the original repository's reading). The latter is available as `r_vr_mode: literal`.
- **r_v (Eq. 5)** = 0.5 r_vd + 0.5 r_vr. **[Paper]**
- **r_h (Eq. 6–7)**: `log I_t − log I_{t−1}` with `log I_t = Σ_i log π_h(i | s_t)` and I_0 the uniform
  distribution. **[Decision]**: the literal `I_t − I_{t−1}` is ≤ 1e-10 for K = 10 and is available as
  `r_h_mode: literal`. Both have the same sign.

## 4. Networks

Two independent actor-critics, each with its own encoder (no shared weights). **[Paper §3.2]** "separate
policies with different value functions"; the topology inside each is a **[Decision]**.

- Encoder (baseline): single-layer LSTM, input 1024, hidden 256. **[Paper §4.3]**
- Horizontal actor: `Linear(256→1)` on each of the K LSTM outputs → softmax over K. Critic V_h:
  `Linear(256→1)` on the last hidden state.
- Vertical actor: `Linear(256→4)` on the LSTM output at the anchor position a_h. Critic V_v(s, a_h):
  `Linear(256→1)` on the same vector, so the value is conditioned on a_h as the paper requires.

See `architecture.md` for shapes and the two attention encoders.

## 5. Optimisation (Algorithm 1)

- One episode per video, batch size B = 1. **[Paper §4.3]**
- Active policy: horizontal for updates 0–9, vertical for 10–19, and so on (E_c = 10, a global update
  counter). **[Paper Alg. 1]**; starting with horizontal is a **[Decision]**.
- Both a_h and a_v are executed at every step whichever policy is active; only the active policy is run
  with gradients. **[Decision]** (Alg. 1 lines 14–17 are ambiguous; Fig. 2 and §3.2 imply a_v always runs).
- Loss for the active policy: `actor + critic`, with actor = `−mean_t log π(a_t) (R_t − V_t)` (advantage
  detached) and critic = `mean_t (R_t − V_t)²`; R_t from Eq. 8, bootstrapped with the active critic at the
  last state when the episode did not terminate. **[Paper Eq. 8–12]**. Eq. 13–14's λ is read as selecting the
  horizontal or vertical loss, matching Algorithm 1. **[Decision]**
- The frozen policy has no gradient; `zero_grad(set_to_none=True)` makes Adam skip its parameters (including
  weight decay).
- Adam, lr 1e-5, weight decay 1e-5, 300 epochs. **[Paper §4.3]**. Gradient-norm clipping at 1.0
  **[Decision]** (not in the paper; kept from the original repository as a stability guard).
- Training videos are shuffled each epoch with the run's seeded RNG. **[Decision]**

## 6. Inference

For each test video and each of 5 fixed initialisation seeds (`10000 + 100·video_index + i`, identical for
every model): start from the seeded random K-frame summary, take greedy (argmax) actions for up to T = 50
steps, stop at termination. **[Decision]**: the paper does not describe test-time initialisation or action
selection. Using fixed seeds makes evaluation deterministic and gives every model the same starting points.

## 7. Evaluation protocol

1. K key frames → sub-sampled score vector (1 at key frames, 0 elsewhere). **[Decision]** (paper: "shots
   we convert from key frames, following [8, 19]", no further detail).
2. Expand to original frames via `picks`; each KTS shot gets the mean score of its frames.
3. 0/1 knapsack over shots with capacity ⌊0.15 · n_frames⌋.
4. F-score (Eq. 16–17) against each annotator's `user_summary`; take the **maximum** over annotators
   (SumMe convention).
5. Kendall τ-b and Spearman ρ between the binary key-frame score vector and `gtscore`. Because the
   prediction is binary with K = 10 ones, these correlations are heavily tied and not directly comparable to
   methods that output dense scores. **[Decision]**
6. Per video: mean over the 5 initialisations. Per fold: mean over its 5 test videos.

## 8. Cross-validation and reporting

- 5 disjoint folds (`splits/summe_5fold.json`, seed 42): each video is tested exactly once; 20 training and 5
  test videos per fold. **[Decision]** (the paper does not describe its split protocol).
- Seeds 0, 1, 2 for every configuration, chosen before any run. No seed or fold was dropped.
- The model evaluated is the one after the final epoch (300). The test fold is used exactly once per run.
- Reported: mean F over the 15 (seed, fold) runs; std across folds (fold scores averaged over seeds);
  std across seeds (fold-means per seed); paired differences with Wilcoxon signed-rank tests and a bootstrap
  CI (`scripts/make_report.py`).
- Each run uses one CPU thread; four runs execute in parallel on a 4-core machine.

## 9. Random baselines

Evaluated with the same code, splits and initialisation seeds:

- **Random key frames**: the exact initial summaries the models start from, i.e. PRLVS with zero edits.
  The difference between a model and this baseline is the effect of the learned editing policy.
- **Random frame scores**: i.i.d. uniform scores per sub-sampled frame.
