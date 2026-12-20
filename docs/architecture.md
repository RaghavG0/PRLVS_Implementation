# Architecture

Shapes use B = 1 (batch size of the paper), K = 10 selected frames, D = 1024 feature size, H = 256 hidden
size, N = number of 2 fps steps in the video (64–649 on SumMe).

## 1. Overall loop

```
                 video features X ∈ R^{N×1024}  (GoogLeNet pool5, 2 fps, precomputed)
                                   │
        reset: K random sorted indices g(1) < … < g(K)
                                   │
   ┌──────────────────────────── step t (≤ T = 50) ─────────────────────────────┐
   │ observation  feats  (1, K, 1024) = X[g(1..K)]                              │
   │              positions (1, K)    = g(1..K)          (attention variants)   │
   │              video  (1, N, 1024) = X                (cross-attention only)  │
   │                                                                            │
   │  Horizontal actor-critic                Vertical actor-critic              │
   │  enc_h → tokens (1,K,H), summary (1,H)  enc_v → tokens (1,K,H)             │
   │  logits_h = Linear(H→1)(tokens) (1,K)   anchor = tokens[:, a_h] (1,H)      │
   │  V_h = Linear(H→1)(summary)     (1,)    logits_v = Linear(H→4)(anchor)(1,4)│
   │  a_h ~ Cat(softmax(logits_h))           V_v = Linear(H→1)(anchor)   (1,)   │
   │                     └────────── a_h ───────────┘                           │
   │                                         a_v ~ Cat(softmax(logits_v))       │
   │                                                                            │
   │  environment: g(a_h) += {−τ_l, +τ_l, −1, +1}[a_v]                           │
   │    order broken → done, move discarded, r_v = 0                            │
   │    else r_v = 0.5·r_vd + 0.5·r_vr                                           │
   │  r_h = log I_t − log I_{t−1},  log I_t = Σ_i log softmax(logits_h)_i        │
   └────────────────────────────────────────────────────────────────────────────┘
                                   │
     after T steps or termination: K key frames → shots → 15 % knapsack summary
```

Training alternates every E_c = 10 episodes between the horizontal policy (loss on r_h, V_h) and the
vertical policy (loss on r_v, V_v); the other policy runs without gradients.

## 2. Encoders

All three encoders return `tokens (B, K, H)` and `summary (B, H)` and are interchangeable inside both policies.
The policy heads are identical across configurations.

### 2.1 Baseline: LSTM (paper)

```
feats (1, K, 1024) ──LSTM(1024→256)──► tokens (1, K, 256), h_K (1, 256)
```

1,312,768 parameters per encoder. Positions are not used: as in the paper, the state is the features only.

### 2.2 Extension A: temporal self-attention over the selected frames (not in the paper)

```
feats (1,K,1024) ─Linear(1024→256)─► + PE(g(j)) ─► x (1,K,256)
x ─► x + MHA(LN(x), LN(x), LN(x))      4 heads × 64, softmax over the K keys
  ─► x + FFN(LN(x))                    256 → 512 (GELU) → 256
  ─► LSTM(256→256) ─► tokens (1,K,256), h_K (1,256)
```

- `PE(g)` is a sinusoidal encoding of the actual frame index g(j), not the token index, so the model sees
  how far apart selected frames are.
- Pre-LayerNorm residual block; no mask is needed (all K tokens are valid and order is not causal).
- 1,315,840 parameters per encoder.

### 2.3 Extension B: cross-attention from selected frames to the whole video (not in the paper)

```
q   = Linear(feats)  + PE(g(j))      (1, K, 256)
ctx = Linear(video)  + PE(0..N−1)    (1, N, 256)      same Linear as q
x   = q + MHA(LN_q(q), LN_kv(ctx), LN_kv(ctx))        softmax over the N keys
x   = x + FFN(LN(x)) ─► LSTM(256→256) ─► tokens, h_K
```

- Each selected frame can look at every frame of the video, including its unselected neighbours, which
  the baseline state never contains.
- 1,316,352 parameters per encoder; attention cost O(K·N) per step.

## 3. Parameter counts (both policies)

| Configuration | Parameters |
|---|---:|
| PRLVS baseline (LSTM) | 2,627,335 |
| + self-attention | 2,633,479 |
| + cross-attention | 2,634,503 |

The attention variants are within 0.3 % of the baseline's size, so a difference in results is not explained
by capacity. They do differ in one more way: the LSTM input is a learned 256-d projection instead of raw
1024-d features.

## 4. Code map

| Concept | File |
|---|---|
| Config + YAML loader | `src/config.py`, `configs/*.yaml` |
| Dataset, splits | `src/data/dataset.py`, `src/data/splits.py` |
| Encoders, attention | `src/models/encoders.py`, `src/models/temporal_attention.py` |
| π_h / V_h, π_v / V_v | `src/models/horizontal_policy.py`, `src/models/vertical_policy.py`, `src/models/actor_critic.py` |
| Environment, rewards | `src/rl/environment.py`, `src/rl/rewards.py` |
| Rollout, greedy inference | `src/rl/rollout.py` |
| A2C losses, alternation, checkpoints | `src/rl/trainer.py` |
| Keyshot evaluation, τ/ρ | `src/evaluation/summe_protocol.py`, `src/evaluation/evaluate.py` |
| One run / CV driver / report | `src/experiment.py`, `scripts/run_cross_validation.py`, `scripts/make_report.py` |
