# Interview preparation

Everything here matches the code on this branch. Numbers come only from `experiments/results/summary_paper.md` and `summary_lrstudy.md`.
If a question goes beyond what was done, say so; the honest answer is stronger than a vague one.

---

## Two-minute explanation

"Video summarisation picks a short set of frames or shots that represents a long video. I reproduced
PRLVS, a 2024 Information Sciences paper that treats it as reinforcement learning without labels. The agent
starts from 10 random key frames and edits them one at a time. A **horizontal policy** chooses which key
frame to edit, and a **vertical policy** chooses whether to move it a big or small step left or right. Each
policy is an LSTM actor-critic trained with A2C, and training alternates between them every 10 episodes. The
vertical reward measures diversity and representativeness of the whole summary, so the agent gets a reward at
every step instead of only at the end.

The repository I started from had the two-policy structure but an evaluation that wasn't the benchmark
protocol and picked checkpoints on the test set. I rebuilt the evaluation (KTS shots, 15% knapsack,
max F-score over annotators), made inference deterministic, wrote 46 tests, and ran 5-fold cross-validation
with 3 seeds. I also tested two attention extensions against the same splits and seeds.

The honest result: the baseline scores 36.0% F, the random 10-frame summaries it starts from score 35.7%,
and neither attention variant beats the baseline. Raising the learning rate tenfold doesn't change that. The
policies learn to avoid ending the episode early, but at test time they edit only 2–3 of the 10 frames and
don't improve their own reward. So I report a careful negative result and can explain where it comes from."

## Five-minute explanation (structure)

1. **Problem and benchmark** (30 s): SumMe, 25 user videos, 15–18 human summaries each; F-score of a 15%
   keyshot summary against the closest human summary.
2. **Why RL and why progressive** (45 s): summary quality is a set function and not differentiable; flat RL
   gets one reward at the end (sparse); PRLVS edits a full summary so every step is rewarded.
3. **Architecture** (90 s): state, two policies, action space, rewards, A2C with alternating updates. Draw the
   diagram from `architecture.md` §1.
4. **What I fixed and why it matters** (60 s): non-standard metric (random scored 4.5% on it vs ~40% on the
   real protocol), test-set checkpoint selection, non-deterministic evaluation, ambiguous reward equations
   made explicit.
5. **Results and what they mean** (60 s): baseline 36.0 vs random key frames 35.7 vs attention 34.8 / 35.6;
   fold std ≈ 5 vs seed std ≈ 0.5; the policy edits only 2–3 frames at test time.
6. **Limitations and next steps** (15 s): see `limitations.md`.

---

## Questions and answers

### 1. What problem does video summarisation solve?
Producing a short version of a video (key frames or key shots) so a viewer gets the content without watching
everything. Benchmarks compare a generated summary with human-made summaries.

### 2. Why use reinforcement learning?
The quality of a summary (is it diverse? does it cover the video?) is a property of the whole selected set
and of discrete choices, so it has no useful gradient with respect to the selection. Policy-gradient RL
optimises the expected reward of sampled selections directly. It also lets the method be unsupervised: the
reward uses only features, not labels.

### 3. Why A2C?
The paper specifies A2C [Konda & Tsitsiklis]. Compared with REINFORCE, the learned critic V(s) is a
baseline that reduces gradient variance: the actor is pushed by the advantage R_t − V(s_t), not the raw
return. It is on-policy and simple, which suits batch size 1 and short episodes.

### 4. What are the actor and the critic?
Actor: the policy π(a|s), here a softmax over anchors (horizontal) or over 4 moves (vertical). Critic: a value
estimate V(s) of expected discounted return. In the code both are linear heads on the LSTM states
(`src/models/horizontal_policy.py`, `vertical_policy.py`).

Losses (`src/rl/trainer.py::a2c_losses`):

```
actor  = −mean_t  log π(a_t | s_t) · (R_t − V(s_t)).detach()
critic =  mean_t  (R_t − V(s_t))²
R_t    =  r_t + γ R_{t+1},  R_{T+1} = V(s_{T+1}) if not terminated else 0      (γ = 0.99)
```

### 5. What is the advantage function?
A(s, a) = Q(s, a) − V(s): how much better action a was than the policy's average from s. A2C estimates it
with the n-step return minus the critic: R_t − V(s_t). Positive advantage raises the action's probability.

### 6. What are the horizontal and vertical policies?
From the paper's "T-type" thinking: first scan across the summary (horizontal: *which* of the K key frames to
revisit, the anchor a_h ∈ {1..K}), then go deep on that one (vertical: *how* to change it,
a_v ∈ {left/right markedly by τ_l, left/right marginally by 1}). π_v is conditioned on a_h: in the code it reads
the LSTM output at the anchor's position. Each has its own critic: V_h(s) and V_v(s, a_h).

Likely follow-up: *how are they trained together?* Alternately. For 10 episodes only the horizontal policy
gets gradients (reward r_h), then 10 episodes for the vertical one (reward r_v). Both always act; the frozen
one simply receives no gradient.

### 7. What is the role of the LSTM?
It encodes the K selected frame features, in temporal order, into per-frame hidden states (used for per-anchor
logits and the vertical policy) and a final hidden state (used by V_h). Hidden size 256 as in the paper.

### 8. What is the state?
The features of the K = 10 selected frames: a (1, 10, 1024) tensor. The paper deliberately keeps it at the
selected frames only. The attention variants add the frame indices and, for cross-attention, the full video.

### 9. What is the action space?
A pair (a_h, a_v): 10 × 4 = 40 joint actions per step, factorised hierarchically. τ_l = ⌊N/50⌋ on the 2 fps
sequence (about 6 steps for a typical video), τ_s = 1.

### 10. How is the reward computed?
Vertical: r_v = 0.5·r_vd + 0.5·r_vr.
- r_vd: mean pairwise (1 − cosine) between selected frames, with pairs more than 2 steps apart counted as 1
  (paper rule). In practice almost every pair is far apart, so r_vd ≈ 0.98 and carries little signal: worth
  saying in an interview.
- r_vr: exp(−mean distance from every video frame to its nearest selected frame) (DR-DSN definition; the
  paper's Eq. 4 is ambiguous and I documented the choice).

Horizontal: r_h = log I_t − log I_{t−1}, with I_t = Π_i π_h(i | s_t). Literal Eq. 7 without the log is ~1e-10
and numerically useless, so I used the log form and made both configurable. Follow-up worth knowing: Π p is
largest for a uniform distribution, so this reward actually pushes π_h towards uniform; I implemented it as
specified and flagged it.

### 11. How is the model trained?
300 epochs, one episode per training video per epoch (batch size 1), up to T = 50 steps, Adam lr 1e-5,
weight decay 1e-5, gradient clipping 1.0, alternating policies every 10 episodes. Each fold trains on 20 videos.

### 12. How is the summary generated?
Start from a fixed seeded random summary, take argmax actions until T steps or termination. The 10 key frames
become a score vector (1 at key frames), shots get the mean score of their frames, and a 0/1 knapsack picks
shots up to 15% of the video length.

### 13. How is the F-score calculated?
Precision = overlap / summary length, recall = overlap / human summary length, F = 2PR/(P+R), at the original
frame rate, against each annotator; SumMe takes the maximum over annotators. Code:
`src/evaluation/summe_protocol.py`. Unit-tested on hand-built cases and a brute-force knapsack check.

### 14. What is SumMe?
Gygli et al., ECCV 2014: 25 user-generated videos (1–6 minutes; holidays, sports, egocentric) with 15–18
human summaries each, each 5–15% of the video. Small, noisy, and the standard benchmark with TVSum.

### 15. How does cross-validation work here?
The 25 videos are split into 5 disjoint folds of 5 (`splits/summe_5fold.json`, seed 42). Each fold trains on
the other 20 and tests on its 5, so each video is tested exactly once. Every configuration uses the same
splits, the same 3 training seeds and the same test-time initialisations. The model after the last epoch is
evaluated once; nothing is tuned on test videos.

Follow-up: *why not the usual random 80/20 splits?* Those overlap (in the common public split file the 5 test
sets cover only 18 videos). Disjoint folds are a proper CV estimate. The trade-off is that numbers are less
directly comparable with some papers.

### 16. Why might temporal attention help?
Two hypotheses, tested separately:
- **Self-attention over the K frames**: each anchor can compare itself with every other selected frame in one
  layer (redundancy detection), and the sinusoidal encoding of the actual frame index tells the policy how far
  apart the frames are, which the baseline state does not contain.
- **Cross-attention to the whole video**: the baseline policy decides to move a frame left or right without
  ever seeing the neighbouring frames. Letting the selected frames attend over all N frames gives it that
  context, and r_vr is defined against the whole video.

### 17. How does temporal self-attention work?
Project features to 256-d, add position encodings, then for each head
`Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V` with Q = XW_Q, K = XW_K, V = XW_V, d_k = 64, softmax over keys.
Heads are concatenated and projected, added residually, then a feed-forward layer, both with pre-LayerNorm.
Shapes: (1, 10, 1024) → (1, 10, 256) → attention weights (1, 10, 10), rows sum to 1 → (1, 10, 256) → LSTM.
For cross-attention the keys/values come from the video: weights (1, 10, N).

### 18. How does attention differ from recurrence?
An LSTM passes information step by step through a hidden state (path length O(L) between distant tokens,
sequential computation, inherent order). Attention connects every pair directly (path length 1, parallel,
O(L²) cost) and has no notion of order unless you add position encodings.

### 19. What are the limitations?
See `limitations.md`. The key ones: SumMe is tiny (5 test videos per fold), results vary a lot across folds;
random summaries already score about 40% F on SumMe; the paper leaves several details unspecified (γ, T,
splits, key-frame-to-shot conversion, test-time initialisation) and has ambiguous equations; I reproduced
SumMe only, not TVSum or the augmented settings; τ/ρ on binary key-frame scores are not comparable with
dense-score methods.

### 20. What experiments support the conclusions?
All from `experiments/results/summary_paper.md` and `summary_lrstudy.md` (5 disjoint folds × 3 seeds):

| | Paper lr 1e-5 | lr 1e-4 |
|---|---:|---:|
| PRLVS baseline | 36.00 | 35.67 |
| + self-attention | 34.76 | 35.97 |
| + cross-attention | 35.58 | 35.22 |
| Random key frames (same starts) | 35.69 | 35.69 |
| Random frame scores | 40.82 | 40.82 |

- At lr 1e-4 nothing differs from anything: baseline vs random key frames −0.02 F (CI [−0.78, +0.74]),
  self-attention vs baseline +0.30 (CI [−0.63, +1.26]), cross-attention vs baseline −0.45 (CI [−1.56, +0.69]).
  So the self-attention deficit at lr 1e-5 does not hold up at the other learning rate.

- Baseline vs random key frames (paper lr): +0.31 F, CI [−0.54, +1.16], Wilcoxon p = 0.60 → no effect.
- Self-attention vs baseline: −1.24 F, 10 of 15 runs lower, CI [−2.21, −0.23] → slightly worse.
- Cross-attention vs baseline: −0.42 F, CI [−1.37, +0.52] → no difference.
- Std across folds ≈ 4–5.5 F, across seeds ≈ 0.5 F: the test videos matter far more than the model.
- Test-time analysis (`policy_analysis.json`): greedy policies change 2–3 of 10 frames; 59–69% of episodes
  stop early on an order violation; r_v of the final summary ≈ 0.777 vs 0.784 for the random start.

Likely follow-up: *so why does training reward go up?* The per-step training reward averages in a 0 on the
step where an episode terminates. Episodes get longer during training (≈14 → 21–29 steps at lr 1e-5, ≈15 → 31 at lr 1e-4), so the average rises
even if the summaries themselves don't get better. That matches the test-time analysis.

---

## Likely follow-ups

- *Why does the paper report 46.3% and you got 36%?* Different/unspecified split protocol, unspecified
  γ/T/initialisation/key-frame conversion, ambiguous reward equations; I documented every choice. I did not
  tune anything to close the gap.
- *Is the difference significant?* Report the Wilcoxon p-values and the bootstrap CI from `summary_paper.md` / `summary_lrstudy.md`, and that
  with 5 folds the smallest possible fold-level p is 0.0625.
- *What would you do next?* TVSum (50 videos, more statistical power), a validation split for model selection,
  dense importance scores from the policy for fairer τ/ρ, and the flat-policy ablation (PRLVS-f) to test the
  paper's central claim that the hierarchy helps.
- *What was the hardest bug?* The evaluation: the original code compared 10 frames to a 2 fps label vector,
  which made random selections score 4.5% instead of ~40%; and the test-set checkpoint selection.
