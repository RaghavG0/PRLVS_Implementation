# Learning-rate selection (not a paper setting)

Why: at the paper's lr = 1e-5, after 300 epochs both policies remain almost uniform
(see docs/experiments.md), so all models sit near the random key-frame floor and a
comparison between them says little.

Rule, fixed before any selection run finished (committed with this file):

1. Train the baseline with lr ∈ {1e-4, 1e-3} on fold 0's 20 training videos, seed 0,
   all other settings as in `configs/prlvs_baseline.yaml`.
2. Criterion: mean training vertical reward `mean_r_v` over the last 30 epochs (from
   the run's training history). This uses no labels and no test videos.
3. Pick the lr with the higher criterion; on a tie (difference < 0.005) pick the
   smaller lr. If neither beats the 1e-5 baseline's value for the same fold and seed,
   report that and keep 1e-5.
4. Use the selected lr, unchanged, for all three configurations in `configs/lr_study/`.

`scripts/train.py` also evaluates the selection runs on fold 0's test videos (it always
does). Those test F-scores are stored in `experiments/lr_selection/` for transparency
and are NOT used for the choice.
