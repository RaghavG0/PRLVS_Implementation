import numpy as np
import pytest
import torch

from src.rl.environment import LEFT_MARGINALLY, RIGHT_MARGINALLY, RIGHT_MARKEDLY, VideoSumEnv
from src.rl.rewards import diversity_reward, horizontal_reward, information, representativeness_reward


def test_diversity_far_pairs_are_one():
    feats = torch.ones(3, 4)  # identical features
    assert diversity_reward(feats, np.array([0, 10, 20])) == pytest.approx(1.0)
    assert diversity_reward(feats, np.array([0, 1, 2])) == pytest.approx(0.0, abs=1e-6)


def test_diversity_matches_eq3_for_close_frames():
    feats = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert diversity_reward(feats, np.array([4, 5])) == pytest.approx(1.0)  # orthogonal -> 1 - 0


def test_representativeness_modes():
    video = torch.eye(4)
    sel_all = video.clone()
    assert representativeness_reward(sel_all, video, "drdsn") == pytest.approx(1.0)  # every frame is a centre
    near_dup = torch.tensor([[1.0, 0, 0, 0], [0.99, 0.01, 0, 0]])
    far = torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    # literal reading rewards near-duplicates; the DR-DSN reading does not
    assert representativeness_reward(near_dup, video, "literal") > representativeness_reward(far, video, "literal")
    assert representativeness_reward(far, video, "drdsn") > representativeness_reward(near_dup, video, "drdsn")


def test_horizontal_reward_log_and_literal():
    uniform = torch.full((4,), 0.25)
    peaked = torch.tensor([0.7, 0.1, 0.1, 0.1])
    r, info = horizontal_reward(peaked, information(uniform, "log"), "log")
    assert info == pytest.approx(float(torch.log(peaked).sum()), rel=1e-6) and r < 0
    r_lit, _ = horizontal_reward(peaked, information(uniform, "literal"), "literal")
    assert r_lit == pytest.approx(0.7 * 0.1**3 - 0.25**4)


def test_env_reset_and_moves(video):
    env = VideoSumEnv(video.features, K=5, tau_l="n_over_50")
    assert env.tau_l == max(1, video.n_steps // 50)
    obs = env.reset(np.random.default_rng(0))
    assert obs.feats.shape == (1, 5, 1024) and obs.positions.shape == (1, 5)
    assert np.all(np.diff(env.selected) > 0)
    env.selected = np.array([0, 10, 20, 30, 40])
    res = env.step(1, RIGHT_MARGINALLY, torch.full((5,), 0.2))
    assert not res.done and env.selected[1] == 11 and 0 <= res.r_v <= 1


def test_env_terminates_on_order_violation(video):
    env = VideoSumEnv(video.features, K=3, tau_l=5)
    env.reset(np.random.default_rng(0))
    env.selected = np.array([10, 12, 30])
    res = env.step(0, RIGHT_MARKEDLY, torch.full((3,), 1 / 3))
    assert res.done and res.r_v == 0.0 and env.selected.tolist() == [10, 12, 30]  # invalid move discarded
    env.selected = np.array([10, 11, 30])
    assert env.step(1, LEFT_MARGINALLY, torch.full((3,), 1 / 3)).done  # duplicate position


def test_env_rejects_short_video(video):
    with pytest.raises(ValueError):
        VideoSumEnv(video.features[:5], K=10)


def test_supervised_horizontal_reward_is_f_score_difference():
    import numpy as np

    from src.rl.environment import VideoSumEnv

    feats = np.random.default_rng(0).standard_normal((60, 8)).astype("float32")
    calls = []

    def f(sel):
        calls.append(sel.copy())
        return float(sel.sum()) / 1000.0  # any deterministic function of the key frames

    env = VideoSumEnv(feats, K=4, r_h_mode="f_score", f_score_fn=f)
    env.reset(np.random.default_rng(1))
    before = float(env.selected.sum()) / 1000.0
    import torch

    res = env.step(3, 1, torch.full((4,), 0.25))  # move the last frame right by tau_l
    if not res.done:
        assert abs(res.r_h - (float(env.selected.sum()) / 1000.0 - before)) < 1e-9
    else:
        assert res.r_h == 0.0


def test_supervised_reward_never_built_for_inference():
    from src.config import Config
    from src.rl.trainer import PRLVSTrainer

    trainer = PRLVSTrainer(Config(r_h_mode="f_score"), seed=0)

    class V:  # no labels available: make_env(training=False) must not touch them
        features = __import__("numpy").random.default_rng(0).standard_normal((40, 1024)).astype("float32")
        n_steps = 40

    env = trainer.make_env(V(), training=False)
    assert env.f_score_fn is None and env.r_h_mode == "log"
