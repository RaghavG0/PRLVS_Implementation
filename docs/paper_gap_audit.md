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

## 4. What can reach paper level honestly

The paper's own supervised variant, **PRLVS-s** (Table 4: 47.6% on SumMe), replaces r_h with an F-score reward
against the ground truth. The ceiling row shows the pipeline can reach 60%+ when the frames are right. This is
the one route where the same RL structure, and the attention extension on top of it, gets a reward that carries
real signal. Model selection would use a validation split carved from the training videos, never test videos.
