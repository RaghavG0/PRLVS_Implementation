# Paper-to-code mapping

Audited commit `968f6e1`. "Used" means the code path is executed by `train.py` (checked by reading the call
graph and by running one epoch, see `repository_audit.md` §6).

| Research paper component | Expected behaviour | Existing implementation | Status | Required action |
|---|---|---|---|---|
| Features φ_v (§4.3) | GoogLeNet pool5, 1024-d | Reads `features` from `eccv16_dataset_summe_google_pool5.h5` (1024-d, 2 fps, L2-normalised). `feature_extractor.py` is empty | Correctly implemented (via precomputed features) | Document provenance and download; delete empty file |
| Dataset (§4.1) | SumMe (25 videos), TVSum (50) | `VideoDataset` loads features, gtscore, gtsummary; ignores `change_points`, `n_frame_per_seg`, `picks`, `user_summary`, `n_frames` | Partially implemented | Load the evaluation fields |
| Canonical split (§4.4) | Not specified in paper; convention is 5 random 80/20 splits | Seeded permutation into 5 disjoint folds; one fold per run | Partially implemented | Commit split files; add CV driver; document choice |
| State s_t (§3.1) | Features of K selected frames, temporal order | `env._get_state()` returns `features[selected_indices]` (sorted) | Correctly implemented | — |
| Initial state (§3.2) | K random frames | `np.random.choice` sorted | Correctly implemented (training) | Seeded RNG; deterministic test-time init |
| Horizontal action a_h (Eq. 1) | Choose anchor among K | `HorizontalPolicy`: per-position logits over K | Correctly implemented | — |
| Vertical action a_v (Eq. 2) | 4 moves, conditioned on a_h | `VerticalPolicy` reads LSTM output at a_h, 4 logits | Correctly implemented | — |
| τ_s, τ_l (§3.1 vs §4.3) | τ_s = 1; τ_l = N/50 **or** 5 | τ_l = max(1, N//50), τ_s = 1 | Partially implemented (one of two readings, undocumented) | Config option + doc |
| LSTM, hidden 256 (§4.3) | LSTM encoder, 256 hidden | Two separate single-layer LSTMs (one per policy), 256 hidden | Correctly implemented (topology unspecified in paper) | Document as engineering decision |
| Critic V_h(s_t) | Separate value function | Linear on final LSTM hidden state | Correctly implemented | — |
| Critic V_v(s_t, a_h) | Separate value function, conditioned on a_h | Linear on anchor hidden state | Correctly implemented | — |
| Diversity r_vd (Eq. 3) | Mean pairwise (1 − cos), pair = 1 if \|Δg\| > 2 | Same, Python double loop | Correctly implemented (literal); signal ≈ constant (0.98) | Vectorise; document weakness |
| Representativeness r_vr (Eq. 4) | Ambiguous; DR-DSN-style "nearest centre" | `exp(−mean_i min_{j≠i} ‖x_i − x_j‖)` over selected frames only: rewards redundancy | Incorrectly implemented (most likely reading not used, undocumented) | Implement DR-DSN reading as default, keep literal as option, document |
| r_v (Eq. 5) | 0.5 r_vd + 0.5 r_vr | Same | Correctly implemented | — |
| r_h (Eq. 6–7) | I_t = Π p(a_h=i\|s_t); r_h = I_t − I_{t−1} | Log-domain: Σ log p_t − Σ log p_{t−1}; I_0 = uniform | Partially implemented (silent deviation) | Make mode configurable; document |
| Returns (Eq. 8) | Discounted, bootstrap V at T | Discounted; bootstrap with V(s_{T+1}) if not terminated, 0 if terminated | Correctly implemented | Document γ (not in paper) |
| Actor losses (Eq. 9–10) | −log π · (R − V) | Same, `.mean()` over steps | Correctly implemented | — |
| Critic losses (Eq. 11–12) | (R − V)² | `mse_loss` | Correctly implemented | — |
| λ / total loss (Eq. 13–14) | As printed: alternates actor vs critic; Algorithm 1: alternates h vs v | Active policy's actor + critic | Partially implemented (Algorithm 1 reading, undocumented) | Document interpretation |
| Alternation + freeze (Alg. 1) | Switch every E_c batches, freeze inactive policy | Switch every 10 updates, but switch/freeze applied *after* the rollout, so it is a no-op | Partially implemented | Switch before rollout; freeze via optimizer param groups or `no_grad` |
| a_v during horizontal cycles (Alg. 1 l.14) | Ambiguous | Always executed | Engineering decision (consistent with Fig. 2) | Document |
| Termination (Eq. 15) | Terminate if order broken | Checked on candidate; invalid move not committed, r_v = 0 | Correctly implemented | Document that the invalid move is discarded |
| Episode length T | Not given | 50 | Engineering decision | Document |
| Optimiser (§4.3) | Adam lr 1e-5, wd 1e-5, B = 1, 300 epochs | Same (+ grad clip 1.0, not in paper) | Correctly implemented | Document grad clip |
| Summary generation (§4.5) | K key frames → shots "following [8, 19]" | Returns K sub-sampled frame indices only | Missing | Key frames → frame scores → KTS shots → 15% knapsack |
| F-score (Eq. 16–17) | P/R/F vs ground truth; SumMe: max over users at full frame rate | Frame-level vs `gtsummary` at 2 fps | Incorrectly implemented | Standard evaluation |
| Rank correlation (§4.2) | Kendall τ, Spearman ρ | Absent | Missing | Implement |
| Model selection | Not described | Best test-fold F over epochs | Incorrectly implemented (leakage) | Final epoch (or train-only validation) |
| CV aggregation | Mean over splits | Absent | Missing | CV driver, per-fold JSON, mean ± std |
| Reproducibility | — | Training seeded; eval not seeded; no result files | Partially implemented | Seed everything; save predictions + configs |
| PRLVS-f flat ablation (Table 4) | Flat policy, reward r_h + r_v | Absent | Missing (optional) | Recommended: tests the hierarchy claim |
| PRLVS-s / PRLVS-a / A & T settings | Supervised reward; extra data | Absent | Not applicable (out of scope for now) | — |
| TVSum | Mean over users, 50 videos | `choices=["summe","tvsum"]` only; no TVSum eval | Not applicable (out of scope for now) | — |
| Self-attention | **Not in the paper** | **Not in the repository** | Not applicable to the baseline | See `temporal_attention_audit.md` |
