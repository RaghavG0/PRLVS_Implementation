# Limitations

## Dataset and statistics

- **SumMe is tiny.** 25 videos; each fold tests on 5. Per-fold F-scores swing by many points depending on
  which videos land in the test fold, so fold-to-fold standard deviation is large compared with differences
  between models.
- **Few independent samples for significance.** 5 folds × 3 seeds = 15 runs per configuration, but runs that
  share a fold share the same test videos, so they are not independent. A fold-level Wilcoxon test has 5
  pairs; its smallest possible two-sided p-value is 0.0625, so no fold-level difference can reach p < 0.05.
- **High random floor.** Under the standard SumMe protocol, random summaries score around 40% F (Otani et al.,
  CVPR 2019 discuss this). Absolute SumMe F-scores therefore say little on their own; the comparison with the
  random baselines in this repository matters more.
- **SumMe only.** TVSum, the OVP/YouTube augmentation (PRLVS-a), the transfer setting, and the paper's K and
  batch-size sweeps were not run.

## Faithfulness to the paper

- **Unspecified details** filled by documented decisions: split protocol, γ, horizon T, test-time
  initialisation and action selection, key-frame-to-shot conversion, network topology beyond "LSTM hidden 256",
  which policy trains first.
- **Ambiguous equations** resolved by documented readings (`methodology.md` §3, §5): Eq. 4 (representativeness),
  Eq. 7 (horizontal reward scale), Eq. 13–14 (λ), Algorithm 1 lines 14–17, τ_l (N/50 vs 5 steps).
- **The horizontal reward rewards a uniform anchor distribution** as written (Π p is maximal when uniform).
  It is implemented as specified, but this probably limits what the horizontal policy can learn.
- **The diversity reward is nearly constant** (≈ 0.98 for random summaries) because of the paper's
  "|Δg| > 2 → 1" rule, so most of the vertical learning signal comes from representativeness.
- **Gradient clipping (1.0)** is not in the paper.
- **The trained policies barely edit at test time.** Greedy policies change 2–3 of 10 starting frames, end
  59–69% of episodes early on an order violation, and finish with slightly lower vertical reward than they
  started with (`policy_analysis.json`). The training-reward increase comes from fewer early terminations, not
  better summaries. The likely causes are the near-constant diversity term, the uniform-anchor horizontal
  reward and the keep-order termination rule; none of these was changed, because doing so would depart from the
  paper.
- **Only two learning rates were run** for the three models (1e-5 from the paper, 1e-4 chosen label-free on
  training reward). Other hyper-parameters (γ, T, E_c, τ_l) were not explored.
- **The flat-policy ablation (PRLVS-f)** was not run, so this repository does not test the paper's claim that
  the hierarchical policy beats a flat one.

## Evaluation

- **Binary predictions.** PRLVS outputs 10 key frames, not dense importance scores. Kendall τ / Spearman ρ on a
  binary vector with 10 ones are heavily tied and not comparable with methods that output dense scores.
- **Final-epoch reporting** avoids test-set leakage but means no early stopping; a validation split carved from
  training videos would be a better model-selection rule.
- **Features are precomputed** (GoogLeNet pool5 at 2 fps from the public h5). No feature extraction from raw
  video is included.

## Extensions

- Both attention variants change two things relative to the baseline: they add attention and they feed the
  LSTM a learned 256-d projection instead of the raw 1024-d features. An ablation with the projection but no
  attention would separate the two effects; it was not run.
- Attention hyper-parameters (4 heads, FFN 512, one block) were set once and not tuned, on purpose: tuning on
  5-video test folds would overfit them.
