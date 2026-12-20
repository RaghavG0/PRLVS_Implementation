# Temporal self-attention audit

## 1. Does attention code exist?

**No.** Evidence:

- `grep -rniE "attention|attn|self_att|transformer|MultiheadAttention|softmax\(.*@"` over the repository
  returns nothing except the softmax calls in the policy heads.
- The repository has two commits (`b7c7d7c`, `968f6e1`) and one branch (`main`). Neither commit contains an
  attention module; the second commit changes 18 lines in `trainer.py`, `train.py` and `requirements.txt`.
- There are no other branches, tags, pull requests, notebooks or result files on GitHub.

So the questions about query/key/value construction, scaling, softmax dimension, masking, residuals,
normalisation, tensor shapes and gradient flow cannot be answered for existing code: there is nothing to
inspect.

## 2. Is attention part of the original paper?

**No.** PRLVS uses LSTM encoders only. The paper mentions self-attention once, to contrast itself with a
competitor: "ACGAN uses multi-head self-attention to pursue global temporal relationships. In contrast, our
PRLVS provides hierarchical reward functions…" (§4.4.1).

## 3. Classification

Of the four requested categories, the closest is **C. Incorrect or incomplete implementation**, in its
strongest form: the extension is **not implemented at all**. It is not D (not in the paper). A and B cannot
apply to code that does not exist.

Consequence for the resume: the claim "Proposed temporal self-attention encoder innovation, improving
F-score to 41.2%" has no supporting code or results. (The owner has already said the numbers are fabricated.)

## 4. Is an attention extension scientifically justified? Where would it go?

The policies see only the K = 10 selected frame features. Two distinct hypotheses are possible:

### Option A: self-attention over the K-frame state (what the resume wording describes)

- **Where:** inside each policy encoder, before the LSTM: `X ∈ R^{B×K×1024} → Linear(1024→256) + temporal
  position encoding → 1 pre-LN Transformer encoder block (multi-head self-attention, 4 heads, FFN, residual)
  → LSTM(256) → heads`. Baseline path (LSTM only) unchanged.
- **Temporal information:** the K tokens are in temporal order, but their *spacing* is lost in the baseline
  state. Use a sinusoidal encoding of the normalised original position `g(j)/N` (not the token index j), so
  attention can see how far apart key frames are, which is exactly what the diversity rule (|Δg| > 2) and
  the τ moves depend on.
- **Hypothesis:** the vertical decision for an anchor depends on how similar it is to *all* other selected
  frames (redundancy). An LSTM sees other frames only through a sequential recurrence; one attention layer
  gives every anchor a direct pairwise comparison.
- **Honest expectation:** with K = 10 tokens, a 256-d LSTM already sees the whole state, and r_vd is almost
  constant. Any gain may be small and within run-to-run variance. Worth testing, but should not be oversold.

### Option B: anchor-to-video cross-attention (better motivated)

- **Where:** selected-frame tokens (queries, K×d) attend over the full video's frame features (keys/values,
  N×d, with temporal position encoding), then the result is concatenated with the LSTM state.
- **Hypothesis:** the paper claims the agent "captures the context information of the whole video at every
  step", but its state contains only the K selected frames. The vertical policy decides whether moving left
  or right improves the summary without ever seeing the neighbouring frames. Cross-attention gives it that
  context, and the representativeness reward is defined against the whole video.
- **Cost:** O(K·N) per step with N ≤ 649 on SumMe: negligible.

### Recommendation

Fix and evaluate the baseline first. Then implement **Option A** (matches the existing resume wording and is
the simplest) and, if compute allows, **Option B** as a second, separately configured variant. All variants
use the same splits, seeds, evaluation code and number of epochs, with separate checkpoints and result files.
Report whatever the numbers turn out to be, including "no significant difference" (paired comparison over
folds × seeds; with 5 folds and 3 seeds the test has low power and that will be stated).

## 5. Tests the extension will need

- Output shape `(B, K, d)` for inputs `(B, K, 1024)`; works for B = 1 and K = 10/15/20.
- Attention weights sum to 1 over the key dimension; no NaNs for duplicate frames.
- Permuting token order while keeping positions changes outputs only through the position encoding.
- Gradients reach the attention parameters after one A2C update (non-zero, finite).
- The attention configuration is the one used in both training and inference (checkpoint stores the config,
  and loading a baseline checkpoint into the attention model fails loudly).
