# Why we get 36% F on SumMe and the paper reports 46.3%: audit (2 Jan 2027)

Every number below was measured in this repo with the trained checkpoints from the main study (paper settings,
lr 1e-5, 5 disjoint folds, seed 0). No new training was run. Scripts: `scripts/audit/`. Raw output:
`experiments/audit/`.

## 1. Measurements

| What was scored (SumMe, max-F over annotators, 15% knapsack) | F (%) |
|---|---:|
| Random key frames (10 per video), our protocol | 35.7 |
| Random frame scores | 40.8 |
| PRLVS as trained, greedy inference (main result) | 36.2 |
| PRLVS, actions sampled at test time (Eq. 1–2 use sampling) | 34.2 |
| PRLVS, sampled, invalid moves skipped instead of stopping | 36.9 |
| PRLVS, dense scores from 20 sampled rollouts (consensus) | 39.1 |
| Random key frames, same consensus conversion (control) | 39.4 |
| PRLVS, dense scores from similarity to key frames | 39.5 |
| Random key frames, same similarity conversion (control) | 39.2 |
| **Key frames that maximise the paper's reward r_v (greedy facility location)** | **36.0** |
| **Key frames found by hill-climbing r_v with the paper's own moves** | **34.3** |
| 10 evenly spaced key frames | 36.0 |
| Ceiling: 10 frames with the highest human score, same binary conversion | 62.0 |
| Ceiling: human mean score used as the prediction | 64.3 |

Checkpoint-selection simulation with 30 random key-frame selectors standing in for 30 checkpoints. This matches
the original repository: it evaluated on the test fold every 10 of 300 epochs and kept the best.

| Split protocol | One checkpoint, no selection | Best of 30, chosen on test F |
|---|---:|---:|
| Our 5 disjoint folds | 38.4 | **47.8** |
| Common 5 random 80/20 splits (PGL-SUM file; only 18 of 25 videos ever tested) | 38.7 | **46.4** |

## 2. What this shows

1. **The evaluation pipeline is not the bottleneck.** Ten well-chosen key frames score 62% through exactly our
   conversion.
2. **The paper's reward does not point at good summaries.** Frames that maximise r_v score 34–36%, no better than
   random. The reward differs little between random and optimal selections (0.79 vs 0.815). Reasons:
   - The diversity term is set to 1 for any pair more than 2 frames apart (§3.2). With 10 frames spread over
     hundreds, it is almost always 1.
   - The horizontal reward (Eq. 6–7) depends only on the policy's own probabilities, not on the video. Its maximum
     is a uniform policy, so the anchor choice cannot learn what matters.
3. **Because of that, no RL fix can reach 46% with this reward.** That holds for sampling, longer episodes, other
   learning rates (we tried 1e-4), or attention. The optimiser is already at the reward's optimum, or close to it,
   and the optimum is random-level.
4. **46–48% can come from the protocol alone.** Picking the best of 30 checkpoints on test videos lifts random
   selectors to 46.4–47.8%. This does not prove the paper did that. The paper does not describe its splits or
   model selection, but it is exactly what the original repository's `train.py` did.

### Every reading of the ambiguous reward

`scripts/audit/reward_readings.py` searches for the key frames with the highest r_v under each reading. It tries
the diversity distance rule at 2 (paper), 20 (DR-DSN) and off, and Eq. 4 in the DR-DSN and literal forms. It then
scores those frames with the standard protocol.

| Diversity rule | Eq. 4 reading | F of reward-optimal frames |
|---|---|---:|
| > 2 (paper) | DR-DSN | 34.2 |
| > 2 (paper) | literal | 31.5 |
| > 20 (DR-DSN) | DR-DSN | 34.2 |
| > 20 (DR-DSN) | literal | 30.2 |
| off | DR-DSN | 37.3 |
| off | literal | 37.1 |

No reading gets clearly above random (35.7 for random key frames, 40.8 for random scores). The horizontal reward
depends only on the policy's probabilities in every reading, so it cannot prefer any frames.

## 3. Every deviation from the paper, and its effect

| # | Item | Paper | Ours | Effect (measured or expected) |
|---|---|---|---|---|
| 1 | Model selection | not stated | last epoch, no test peeking | the original repo's test-set picking is worth ~+10 F even for random (table above) |
| 2 | Splits | not stated (field convention: 5 random 80/20, overlapping) | 5 disjoint folds | ~0.3 F on honest evaluation (38.4 vs 38.7) |
| 3 | Test-time actions | sampled (Eq. 1–2); test procedure not stated | greedy argmax, 5 fixed starts averaged | −2 to +0.7 F (34.2–36.9) |
| 4 | Key frames → shots | "following [8, 19]", no details | score 1 at key frames, mean per KTS shot, knapsack | dense conversions +3.5 F, but random gains the same |
| 5 | Eq. 4 (representativeness) | ambiguous indices | every frame to its nearest selected frame (DR-DSN) | the literal reading rewards redundant frames; optimum of our reading is random-level |
| 6 | Eq. 6–7 (horizontal reward) | product of K probabilities (~1e-10) | log of the product | same optimum (uniform policy); no video information either way |
| 7 | τ_l (big move) | N/50 in §3.1, "five steps" in §4.3 | N/50 | untested; cannot change the reward ceiling |
| 8 | Diversity distance rule | "> 2" frames | > 2 (literal) | makes r_vd ≈ 1; DR-DSN uses 20 |
| 9 | γ, T, gradient clipping | γ, T not given; no clipping | 0.99, 50, clip 1.0 | clipping is our addition; no effect on the ceiling |
| 10 | Loss schedule (Eq. 13–14) | λ alternates actor/critic | actor+critic of the active policy, as in Algorithm 1 | untested; cannot change the ceiling |
| 11 | Network topology | "LSTM, hidden 256" | two separate 1-layer LSTMs | unspecified in paper |
| 12 | Data, features, K, lr, wd, batch, epochs, E_c | SumMe, GoogLeNet pool5, 10, 1e-5, 1e-5, 1, 300, 10 | same | none |

## 4. Supervised-reward attempts (PRLVS-s and our extensions)

**Ceiling check.** `scripts/audit/reachable_ceiling.py` starts from the same 5 test initialisations and greedily
applies the paper's moves (±τ_l, ±τ_s) using the *true* F-score. It reaches 51.05% F at T = 10, 50 and 200
(`experiments/audit/reachable_ceiling.json`). A policy that picked the right moves could therefore beat the paper's
46.3% inside this framework, and within 10 moves.

**Pilots.** Seed 0, 5 disjoint folds, SumMe, max-F. Each model was picked by the best F on 4 held-out
*training* videos (checked every 10 epochs), never on test videos. "Δ random" is the mean per-fold difference
from random key frames. Random key frames are the same 5 starting summaries the policy edits, so Δ = 0 means the
policy did not improve on where it started.

| Config | What it is | Folds | Mean F | Δ random | Folds > random by 0.5 |
|---|---|---:|---:|---:|---:|
| random key frames | starting summaries | 5 | 35.69 | 0 | – |
| `prlvs_s` | paper's PRLVS-s: r_h = ΔF, paper lr 1e-5 | 5 | 36.01 | +0.32 | 2 |
| `prlvs_sv_lr1e4` | ours: ΔF for both policies, lr 1e-4 | 5 | 36.64 | +0.96 | 2 |
| `prlvs_sv_cross_lr1e4` | same + cross-attention (stopped early) | 4 | 34.07 | −0.18 | 1 |
| `prlvs_sv_look_lr1e4` | same + lookahead heads (see below) | 5 | 36.39 | +0.70 | 3 |
| `prlvs_gt_look_lr1e4` | lookahead + dense human-score reward (stopped early) | 2 | 37.40 | +0.63 | 1 |
| `prlvs_gt_look_lr1e3` | same, lr 1e-3 (stopped early) | 2 | 36.62 | −0.15 | 0 |

The **lookahead heads** (`src/models/lookahead.py`, our extension) let each policy see the features of the frames
that each of the 4 moves would land on, instead of only the current frames. The paper's idea of "checking
adjacent frames" suggests this, but the paper does not describe it. The **dense human-score reward** gives the
change in the mean h5 `gtscore` of the K frames, so every move gets a signal (also our extension).

**Reading.** No configuration clearly beats its own starting point. The best gains are under +1 F, and for every
config at least two folds are at or below random. With one seed and 5 folds, that is not evidence of learning.
Validation curves are noisy (±3 F between checks on 4 videos) and mostly peak early. Training on one video with
lr 1e-3 does raise the episode return (0.007 → 0.036), so the optimiser works. The policy fails to
*generalise* from 16 training videos. We did not run 3 seeds for any config, because none passed the pilot.

## 5. Verdict

- PRLVS as described (unsupervised) gives 36.0% F, the same as the random summaries it starts from. This is the
  paper-faithful result.
- The paper's own supervised variant, PRLVS-s (47.6% in Table 4), gives 36.0% here too.
- Our extensions (ΔF for both policies, attention, lookahead heads, dense reward) give at most +1 F, which is not
  significant.
- The paper's 46.3% cannot be reached with what the paper describes under an evaluation that never looks at test
  videos. The test-set checkpoint picking in the original code is enough to produce ~46–48% from random selectors
  (Section 1).

## 6. More training data, and what limits PRLVS (2 Jan 2027, part 2)

The user asked us to train on more and longer videos, deviating from the paper where needed while keeping the core
algorithm (two policies, A2C, progressive rewards) and the attention extension. We added the paper's own
**Augmented** setting (Table 5, following [8]): TVSum 50 + OVP 50 + YouTube 39 videos join every fold's training
set, and the SumMe test folds are unchanged. See `data/README.md` and `scripts/prepare_extra_data.py`. The
extra videos average 198–470 sampled frames, against 293 for SumMe, and the longest has 1,518.

### Limit checks

| Check | Script | Result |
|---|---|---|
| Does the trained policy improve its *own training* videos? | `audit/train_vs_test.py` | +0.96 F on training videos, +0.39 on test (`prlvs_sv_lr1e4`, 5 folds). It is not overfitting; it barely learns at all |
| What does it do at test time? | fold records | ~16–24 moves (median 16), but only 2–3 of the 10 frames ever move |
| How much "which frames matter" signal do the features hold? MLP trained directly on human scores | `audit/feature_learnability.py` | top-10 frames: SumMe train only 34.2, + extra 37.3, extra only 39.2. One frame per shot: 37.4 / 38.9 / 41.1. Dense scores: 39.6 / 41.8 / 42.5 (random scores 40.8) |
| How far do the paper's moves get if they follow that learned score perfectly? | `audit/guided_ceiling.py`, `audit/guided_tau.py` | τ_l = N/50 (paper): 36.0 (T = 20), the same as random. With T = 50: N/20: 38.1. N/10: 38.6. N/5: 38.6 |
| Same with the *true* F-score as guide (oracle, Section 4) | `audit/reachable_ceiling.py` | 51.05 |

Three things limit PRLVS here:

1. **Little learnable signal.** Even a directly supervised scorer that picks 10 frames reaches only 37–41% on
   SumMe. More data helps it by +3.7 F, and SumMe's own labels add little.
2. **Local moves from a random start.** Following a learned score with the paper's moves (±N/50, ±1) gains
   nothing over the random start. Only the true F (oracle) makes those moves useful. Bigger moves raise the
   guided ceiling to ~38.6.
3. **The RL signal is weak.** The ΔF reward is mostly 0, because most moves stay in the same shot. The policies
   gain only ~1 F even on the videos they were trained on.

### Augmented-setting pilots (fold 0, seed 0, random key frames = 33.98)

All use lr 1e-4, 60 epochs (159 training videos, ~9.5k updates) and model selection on 4 held-out SumMe
training videos every 5 epochs.

| Config | What changes | F |
|---|---|---:|
| `prlvs_aug` | paper PRLVS (unsupervised rewards) + extra videos | 33.00 |
| `prlvs_sv_aug` | ΔF reward for both policies | 33.27 |
| `prlvs_sv_cross_aug` | + cross-attention | 33.46 |
| `prlvs_sv_self_aug` | + self-attention | 30.24 |
| `prlvs_fix_aug` | ΔF + masked invalid moves (episodes run T = 20) + lookahead heads + auxiliary importance loss | 34.61 (last epoch 35.58) |
| `prlvs_fix_cross_aug` | same + cross-attention | 34.42 |
| `prlvs_fix_tau10_aug` | same as `prlvs_fix_aug` with τ_l = N/10 | 32.22 |

One fold has a noise level of about ±2 F, so none of these shows clear learning. The paper reports 49.7% for this
setting; paper PRLVS gets 33.0 here. More data on its own does not help the RL policy. It does help a supervised
importance model, which sets the realistic target: about 38–39% with PRLVS-style moves, and about 41% with free
selection of 10 frames.

## 7. Importance-guided PRLVS (our extension): 5 folds, Augmented setting

Section 6 shows that the policy never learns *which frames matter*, and that a learned importance score with
bigger moves has a ceiling of about 38.6. So we give the policies that knowledge directly and keep the PRLVS core:
two policies (anchor + move), A2C, alternating updates every E_c = 10, and the progressive reward.

- The candidate encoders of both policies get an importance head, pre-trained for 1,600 updates (lr 1e-3, MSE
  to min-max scaled `gtscore`) on the fold's training videos only: SumMe train minus 4 validation videos, plus
  TVSum/OVP/YouTube.
- The policies' logits get `+ beta * (predicted importance of the candidate frame - of the current frame)`.
  `beta` is learned, initialised to 20. The horizontal policy uses each frame's best move gain.
- RL then trains both policies with the ΔF reward for both (as in Section 4), with the auxiliary importance
  loss kept on, masked invalid moves, T = 20, big move N/10, lr 1e-4 and 40 epochs.
- Model selection: best F on the 4 validation videos, checked at epoch 0 (the guided policy before RL) and
  every 5 epochs. Test videos are never used.
- N/10 was chosen from the guided-ceiling diagnostic, which ran on the test folds. This is a test-informed
  design choice and we disclose it. N/20 scored almost the same (38.1 vs 38.6).

Configs: `prlvs_guided_aug.yaml` (LSTM), `prlvs_guided_cross_aug.yaml` (cross-attention). Seed 0.

| | Fold 0 | 1 | 2 | 3 | 4 | Mean F | Δ random |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random key frames (starting summaries) | 33.98 | 39.57 | 35.68 | 27.78 | 41.43 | 35.69 | 0 |
| Guided prior only, no RL (`audit/guided_prior_only.py`) | 33.60 | 43.65 | 40.98 | 22.86 | 42.00 | 36.62 | +0.93 |
| **Guided PRLVS, LSTM** (best-validation model) | 35.77 | 43.65 | 40.98 | 26.10 | 42.00 | **37.70** | **+2.01** |
| same, last epoch (no model selection) | 36.16 | 43.10 | 38.68 | 27.20 | 42.20 | 37.47 | +1.78 |
| **Guided PRLVS, cross-attention** (best-validation) | 35.05 | 42.56 | 40.98 | 25.57 | 42.00 | **37.23** | **+1.55** |
| same, last epoch | 34.20 | 42.38 | 39.17 | 24.37 | 44.38 | 36.90 | +1.21 |
| Paper PRLVS, Augmented setting (paper Table 5) | | | | | | 49.7 | |

The selected epochs were [30, 0, 0, 15, 0] for the LSTM and [25, 35, 0, 5, 0] for cross-attention. Epoch 0 is
the guided policy before RL. The prior-only run reproduces the full run exactly on the folds where epoch 0 was
chosen (43.65, 40.98, 42.00), which checks that it is deterministic.

**Per-video test** (`audit/paired_vs_random.py`, 25 videos, one training seed):

| Config | Mean Δ vs random | 95% bootstrap CI | Wilcoxon p | Videos better / worse |
|---|---:|---|---:|---|
| Guided PRLVS, LSTM | +2.01 | −0.53 to +5.00 | 0.60 | 12 / 13 |
| Guided PRLVS, cross-attention | +1.55 | −1.03 to +4.58 | 0.73 | 11 / 14 |
| `prlvs_sv_lr1e4` (Section 4) | +0.96 | +0.07 to +1.93 | 0.10 | 13 / 7 |
| `prlvs_baseline` (paper, canonical) | +0.52 | −1.06 to +2.03 | 0.22 | 14 / 6 |

**Reading.**

- Importance guidance gives the largest mean gain of anything we tried: 37.7%, or +2.0 over random on 4 of 5
  folds. RL adds about +1.1 on top of the guided prior, so the RL part does contribute.
- The gain is not significant. It comes from a few videos with large gains, about as many videos get worse, and
  the CI includes 0. Only one training seed was run.
- Cross-attention does not beat the LSTM (−0.5). On folds where validation picked epoch 0 the two are identical,
  because the guidance term sets the actions.
- The result sits where Section 6 predicted (ceiling ≈ 38.6), and 12 points below the paper's 49.7 for the
  same setting.
