# Paper analysis: Progressive Reinforcement Learning for Video Summarization (PRLVS)

**Reference.** G. Wang, X. Wu, J. Yan. *Progressive reinforcement learning for video summarization.*
Information Sciences 655 (2024) 119888. doi:10.1016/j.ins.2023.119888

This document is the specification used for the faithful baseline. Every statement is tagged:

- **[Paper §x / Eq. n]**: stated in the paper.
- **[Ambiguous]**: the paper says something, but it can be read more than one way or is internally inconsistent.
- **[Unspecified]**: the paper does not say; the implementation must make (and document) an engineering decision.

---

## 1. Problem being solved

Given a video `v = {v_1, …, v_N}`, produce a short summary that conveys the video's content.
PRLVS is a **key-frame selection** method: it outputs `K` key frames, which are later converted to
shots for evaluation **[Paper §3.1, §4.5]**. It is trained **without human annotations** (unsupervised
reward) **[Paper abstract, §3.2]**.

Two problems motivate it **[Paper §1, §3]**:

1. **Limited data**: few videos have frame-level importance labels (SumMe has 25 videos).
2. **Sparse reward**: a flat RL policy that picks frames one by one only receives the global
   summary reward at the end of the episode, which makes convergence hard.

## 2. Why reinforcement learning

Summary quality (diversity, representativeness) is a property of the **whole set** of selected frames
and is not differentiable with respect to discrete selections. RL optimises such set-level,
non-differentiable objectives directly. PRLVS densifies the reward by **editing** a complete summary
at every step, so a reward for the *whole* summary is available after every action, not only at the end
**[Paper §1]**.

## 3. How the architecture works ("T"-type thinking)

The agent keeps an **intermediate summary** of `K` frames (initialised randomly) and improves it
progressively **[Paper §3.2, Optimization]**. Each step has two decisions:

```
           state s_t = features of the K currently selected frames (in temporal order)
                                     |
             +-----------------------+------------------------+
             |                                                |
   Horizontal policy  π_h(a_h | s_t)                 (value V_h(s_t))
   "which key frame do I edit?"  a_h ∈ {1..K}  (the *anchor*)
             |
             v
   Vertical policy    π_v(a_v | s_t, a_h)            (value V_v(s_t, a_h))
   "how do I move it?"  a_v ∈ {left markedly, right markedly,
                               left marginally, right marginally}
             |
             v
   Environment: move anchor frame g(a_h) by ±τ_l or ±τ_s  ->  s_{t+1}
   rewards: r_v (diversity + representativeness), r_h (information of π_h)
   terminate if the K frames are no longer in temporal order
```

"Horizontal" = breadth: choose *which* of the K selected frames to work on (scan across the summary).
"Vertical" = depth: decide *how* to change that one frame by searching its temporal neighbourhood
**[Paper §1, §3.1 Policy, Fig. 1–2]**.

## 4. Components and their roles

| Component | Definition | Source |
|---|---|---|
| Feature extractor φ_v | GoogLeNet (pool5), 1024-d per frame | [Paper §4.3] |
| State s_t | Features of the K selected frames at step t, kept in temporal order | [Paper §3.1 State] |
| Mapping g(j) | j-th key frame -> original frame index | [Paper §3.1] |
| Horizontal action a_h | Index of the anchor among the K selected frames | [Paper §3.1 Action, Eq. 1] |
| Vertical action a_v | 4 moves: ±τ_l ("markedly"), ±τ_s ("marginally") | [Paper §3.1 Action, Eq. 2] |
| τ_s | 1 frame | [Paper §3.1, §4.3] |
| τ_l | **N/50** in §3.1, but **"five steps"** in §4.3 | **[Ambiguous]** |
| Horizontal policy π_h | Actor over K anchors + critic V_h(s_t) | [Paper §3.1, §3.2] |
| Vertical policy π_v | Actor over 4 moves, conditioned on a_h; critic V_v(s_t, a_h) | [Paper §3.2] |
| Network | "The size of the hidden feature in the LSTM is 256" | [Paper §4.3] |
| Network topology (shared vs separate LSTM, how a_h conditions π_v, head sizes) | — | **[Unspecified]** |
| Size of summary K | 10 (ablation: 10/15/20) | [Paper §4.3, Table 6] |
| Termination | "Keep-order": terminate if any g(j) > g(j+1) after a_v | [Paper Eq. 15] |
| Initial state | K random frames | [Paper §3.2 Optimization] |
| Episode length T | "max time step T" | **[Unspecified value]** |
| Discount γ | used in Eq. 8 | **[Unspecified value]** |

## 5. Mathematical formulation

### 5.1 Vertical reward (interacts with the environment)

Diversity **[Eq. 3]**:

```
r_vd = 1/(K(K-1)) Σ_i Σ_{j≠i} (1 - cos(x_i, x_j)),  and the pair term is set to 1 if |g(j) - g(i)| > 2
```

The "set to 1 if |g(j)−g(i)| > 2" rule is stated in the text **[Paper §3.2]**. Consequence (measured, see
`repository_audit.md` §6): with K=10 random frames in a video of ~300 sub-sampled frames, almost every pair is
more than 2 frames apart, so r_vd ≈ 0.98 ± 0.02 regardless of content. The term carries very little signal.

Representativeness **[Eq. 4]**:

```
r_vr = exp( -1/K Σ_i min_{j<K} || x_i - x_j ||_2 )
```

**[Ambiguous]**. Read literally (min over all selected j, including j = i) the min is 0 and r_vr ≡ 1.
Excluding j = i (the existing repo's choice) rewards selected frames that are *close* to each other, which
works *against* diversity. The text says "minimal distance between a selected frame and its nearest
*cluster centre*" and the reward is described as "similar to the diversity-representativeness reward [10]".
In [10] (Zhou et al., DR-DSN) representativeness is `exp(-mean_{t=1..N} min_{j∈S} ||x_t - x_j||)`, i.e. the
**selected frames act as cluster centres for all frames of the video**. That reading is the only one
consistent with the word "representativeness" and with [10]. Both readings must be configurable and the
choice documented.

Combined **[Eq. 5]**: `r_v = 0.5 r_vd + 0.5 r_vr`.

### 5.2 Horizontal reward (no direct interaction with the environment)

**[Eq. 6–7]**:

```
I_t = Π_{i=1..K} p(a_h = i | s_t)          r_h = I_t - I_{t-1}
```

**[Ambiguous]** in two ways:

1. Numerically, `I_t` for K=10 is at most `(1/10)^10 = 1e-10` (the product is maximised by the uniform
   distribution), so `r_h` as written is ~1e-10 and effectively zero. A log-domain version
   `log I_t − log I_{t−1}` (what the existing repo implements, undocumented) keeps the sign but changes the scale.
2. The motivation ("the less likely an event is, the richer the message") describes self-information
   `−log p`, but Eq. 6 is a product of probabilities, which is largest when π_h is *uniform*. As written,
   r_h rewards π_h for becoming flatter. This is what the paper specifies, so the faithful baseline keeps it,
   but it is flagged as a likely source of weak horizontal learning.

r_h is a function of π_h's own output distribution, not of the summary; the paper argues it "reflects the
influence of the following steps executed by selecting a frame".

### 5.3 Returns, actor and critic losses

**[Eq. 8]** n-step returns with bootstrap at T:

```
R^h_t = r^h_t + γ R^h_{t+1},  R^h_T = r^h_T + γ V_h(s_T)
R^v_t = r^v_t + γ R^v_{t+1},  R^v_T = r^v_T + γ V_v(s_T, a^h_T)
```

**[Eq. 9–10]** actors (A2C, advantage = R − V):

```
L(θ_πh) = -1/B Σ_b Σ_t log π_h(a^h_t|s_t) (R^h_t - V_h(s_t))
L(θ_πv) = -1/B Σ_b Σ_t log π_v(a^v_t|s_t,a^h_t) (R^v_t - V_v(s_t,a^h_t))
```

**[Eq. 11–12]** critics: squared error `(R_t − V)^2`, averaged over the batch.

**[Eq. 13–14]** balance factor and total loss:

```
λ = floor(E_t / E_c) mod 2
L = λ (L(θ_πh) + L(θ_πv)) + (1 - λ) (L(θ_Vh) + L(θ_Vv))
```

**[Ambiguous]**. As printed, λ alternates between *all actor losses* and *all critic losses*. That
contradicts Algorithm 1, where the alternation is between the **horizontal** and **vertical** policy
(lines 5–8, 19–27). The formulation is credited to [36] (Wu et al., TSP-PRL, AAAI 2020), where (from my
recollection, not re-verified against that paper here) λ switches between the root-policy and leaf-policy
losses. The faithful baseline follows **Algorithm 1**: in a horizontal cycle the loss is
`L(θ_πh) + L(θ_Vh)`, in a vertical cycle `L(θ_πv) + L(θ_Vv)`. This is documented as an interpretation.

### 5.4 Training procedure (Algorithm 1)

```
initialise θ; policy = vertical
for epoch in 1..E_t:
    for j, batch in enumerate(batches):
        if j % E_c == 0:
            policy = not policy; freeze the other policy
        s = random K-frame summary
        for t in 0..T:
            a_h ~ π_h(.|s);  get s', r_h
            if policy == vertical:
                a_v ~ π_v(.|s, a_h);  get s', r_v
        compute returns (Eq. 8) and the active policy's actor+critic losses
        opt.zero_grad(); backward; opt.step()
```

**[Ambiguous]** Lines 12–17 say a_v is only performed when the vertical policy is being trained. But
a horizontal action alone does not change the summary (it only chooses an anchor), so `s_{t+1}` would equal
`s_t` during horizontal cycles. The figure (Fig. 2) and the text ("the horizontal policy interacts with the
environment through the vertical policy") indicate that a_v is always executed and the frozen/unfrozen status
only controls which parameters receive gradients. The existing repo adopts this reading; it is kept and
documented.

Note: Algorithm 1 places `opt.zero_grad()` immediately before `opt.step()` with no `backward()` in
between, which taken literally would never update anything. This is clearly a typesetting omission.

### 5.5 Hyper-parameters **[Paper §4.3]**

| Setting | Value |
|---|---|
| Features | GoogLeNet pool5, 1024-d |
| LSTM hidden size | 256 |
| K | 10 |
| τ_s / τ_l | 1 / "5 steps" (§4.3) vs N/50 (§3.1) |
| E_c (switch period) | 10 |
| Optimiser | Adam, lr 1e-5, weight decay 1e-5 |
| Batch size B | 1 |
| Epochs | 300 |
| γ, T | **not given** |

## 6. How the policy learns

Both policies are A2C actor-critics trained on-policy. The vertical policy learns, given an anchor, which
move improves diversity/representativeness of the whole summary. The horizontal policy learns which anchor
to pick, rewarded by the change of `I_t`. Training alternates every `E_c` batches; the inactive policy is
frozen. Because every step returns a reward for the complete current summary, the vertical policy receives
dense feedback.

## 7. How summaries are generated

1. Initialise K frames (randomly per the paper; how test-time initialisation is done is **[Unspecified]**).
2. Roll out the policies for up to T steps (stochastic or greedy at test time: **[Unspecified]**), stopping
   early if the order is violated.
3. The K final key frames are converted to **shots** "following [8, 19]" **[Paper §4.5]**. In [8] and [19]
   the convention is: KTS shot boundaries, shot score from frame scores, 0/1 knapsack selecting shots under a
   budget of 15% of the video length. The exact conversion from K key frames to frame scores is
   **[Unspecified]**.

## 8. How performance is evaluated

- **F-score** (Eq. 16–17): `P = |A∩B|/|A|`, `R = |A∩B|/|B|`, `F = 2PR/(P+R)`, between the generated summary
  A and ground-truth summary B. On SumMe the community convention (from [10] and others) is to compute F
  against **each** user summary at the original frame rate and take the **maximum**; on TVSum, the **mean**.
  The paper does not restate this; it is the standard protocol for the comparisons in Table 2.
- **Rank correlation**: Kendall's τ and Spearman's ρ (following [37], Otani et al.).
- **Splits**: the paper does **not** describe the canonical split protocol (number of splits, whether they
  are disjoint folds, number of runs, or model selection). It only describes the Augmented setting
  ("randomly use 20% of the given database as the testing set"). The common convention for the methods it
  compares against is **5 random 80/20 splits** and the mean F-score over the 5 test sets. **The paper does not
  say "5-fold cross-validation"**; the existing repo's docstring claims that it does.

## 9. Reported results (for reference only; not reproduced yet)

| Table | SumMe | TVSum |
|---|---|---|
| PRLVS F-score (Table 2) | 46.3 | 63.0 |
| PRLVS τ / ρ (Table 3) | 0.075 / 0.089 | 0.080 / 0.131 |
| PRLVS-f, flat policy (Table 4) | 42.7 | 58.6 |
| PRLVS-s, supervised r_h (Table 4) | 47.6 | 62.0 |
| PRLVS-a, +OVP/YouTube (Table 4) | 46.9 | 63.1 |
| K = 10 / 15 / 20 (Table 6) | 46.27 / 47.00 / 46.26 | 62.98 / 61.33 / 62.14 |
| B = 1…64 (Table 7) | 46.05–46.27 | 62.98–63.18 |

Context that matters for interpretation: under the standard SumMe protocol a **random** summary already
scores around 40–41% F (Otani et al. [37]; our own measurement in `repository_audit.md` §6 gives 40.8%).

## 10. Experiments needed to reproduce the paper

Minimum (this project, SumMe only, compute-feasible on CPU):

1. PRLVS canonical setting on SumMe, K=10, 5 splits, F-score (max over users) + Kendall τ / Spearman ρ.
2. Random baseline under the identical protocol (sanity floor).
3. PRLVS-f (flat policy, r_h + r_v) ablation, to test the paper's central claim that the hierarchy helps.

Optional / out of scope unless requested: TVSum, PRLVS-s, PRLVS-a, Augmented/Transfer settings (need OVP
and YouTube features), K and B sweeps, cross-dataset.

## 11. Is self-attention part of the paper?

**No.** The PRLVS architecture contains no attention. The only mention is in the related-work comparison:
"ACGAN uses multi-head self-attention to pursue global temporal relationships. In contrast, our PRLVS provides
hierarchical reward functions…" **[Paper §4.4.1]**. Any attention module is therefore an extension, not part of
the reproduction. See `temporal_attention_audit.md`.
