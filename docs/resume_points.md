# Resume points

Every claim below is backed by code and result files in this repository. The earlier figures (37.76% F,
41.2% F with attention, a 3.44-point gain, a variance drop from 7.22 to 5.8) were not produced by any code
here and must not be used.

**Verified numbers you may quote** (SumMe, 5 disjoint folds × 3 seeds, max-F over annotators):
PRLVS baseline 36.0% F (std 4.8 across folds) at the paper's settings; random key frames 35.7%; random
frame scores 40.8%. Neither attention variant improved on the baseline (self-attention −1.2 points,
cross-attention −0.4 points; see `experiments.md` for the CIs and tests). At lr 1e-4 (chosen label-free) the
baseline scores 35.7%, self-attention 36.0% and cross-attention 35.2%; every difference from the baseline and
from random key frames has a 95% CI that includes 0 (`experiments.md` §3).

Do **not** describe the attention variants as an improvement, and do not quote a SumMe F-score without the
random baseline next to it.

---

## 1. Concise (two bullets)

- Reproduced **PRLVS** (Information Sciences 2024) in **PyTorch**: a hierarchical **A2C** video summariser
  with separate horizontal (which key frame to edit) and vertical (how to move it) **LSTM** actor-critics;
  rebuilt the SumMe keyshot evaluation and ran 5-fold × 3-seed cross-validation with paired significance tests.
- Built **temporal self-attention** and **video cross-attention** encoder variants and compared all models
  over 90+ training runs under one protocol; showed none beat a random-key-frame baseline (≈36% F) and traced
  why, instead of reporting an unsupported gain.

## 2. Technical (three bullets)

- Implemented PRLVS's MDP (10-frame state, 10 × 4 hierarchical action space, keep-order termination),
  diversity/representativeness and information rewards, and alternating dual-policy A2C training in PyTorch;
  documented each ambiguous equation (Eq. 4, 7, 13–14) as a configurable, tested choice.
- Replaced a non-standard metric (random selections scored 4.5%) and test-set checkpoint selection with the
  standard protocol (KTS shots, 15% knapsack, max-F over annotators, Kendall τ / Spearman ρ), fixed 5-fold
  splits, final-epoch reporting and Wilcoxon / bootstrap paired tests.
- Added self-attention and cross-attention encoders with matched parameter counts (2.63M); across 90+ runs
  neither beat the baseline (36.0% F) or the random-start floor (35.7%). Diagnosed that the greedy policy edits
  only 2–3 of 10 frames and does not raise its own reward at test time.

## 3. SDE-oriented

- Refactored a single-script research prototype into a modular PyTorch package (data, models, RL, evaluation)
  with YAML configs, a parallel cross-validation runner that resumes after interruption, per-run JSON records
  with git hash, and 46 pytest tests, including a brute-force knapsack check and gradient-flow tests.
- Cut baseline training time about 2× by recomputing the A2C update in one batched pass instead of per step, and verified
  the change was exact: re-runs reproduced earlier F-scores to two decimals.
- Found and fixed evaluation bugs (wrong metric, test-set model selection, non-deterministic inference) that
  made the original numbers unverifiable.

## 4. AI/ML-oriented

- Reproduced a hierarchical actor-critic video summarisation method (PRLVS) on SumMe with a rigorous protocol:
  disjoint 5-fold CV, 3 seeds, random baselines evaluated from the same initial summaries, and a label-free,
  pre-registered learning-rate selection.
- Tested two attention hypotheses (self-attention over selected frames, cross-attention to the full video):
  both raised the unsupervised training reward faster, but neither improved held-out F-score. Reported
  the negative result with paired tests.
- Showed that the paper's unsupervised reward and greedy inference barely change the initial summary on SumMe
  (2–3 of 10 frames edited, no reward gain at test time), a likely contributor to the gap to the reported 46.3% F.

---

## Interview one-liner

"I reproduced a 2024 hierarchical RL video summariser, fixed its evaluation, and found that under a fair
protocol it, and my attention extensions, don't beat a random starting summary on SumMe. I can explain
exactly why."
