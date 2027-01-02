import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import Config, load_config
from src.data.splits import load_splits, make_kfold_splits
from src.rl.trainer import PRLVSTrainer, a2c_losses, discounted_returns
from src.rl.rollout import evaluate_actions, rollout

ROOT = Path(__file__).resolve().parents[1]


def test_discounted_returns():
    r = discounted_returns([1.0, 1.0, 1.0], 0.5, bootstrap=2.0)
    assert torch.allclose(r, torch.tensor([1 + 0.5 + 0.25 + 0.25, 1 + 0.5 + 0.5, 1 + 1.0]))


def test_a2c_losses_finite_and_signed():
    v = torch.tensor([0.0, 0.0], requires_grad=True)
    lp = torch.log(torch.tensor([0.5, 0.25], requires_grad=True))
    actor, critic = a2c_losses(lp, v, torch.tensor([1.0, 2.0]))
    assert actor.item() == pytest.approx(-(np.log(0.5) * 1 + np.log(0.25) * 2) / 2)
    assert critic.item() == pytest.approx((1 + 4) / 2)


def snapshot(m):
    return {k: t.clone() for k, t in m.state_dict().items()}


def changed(before, m):
    return any(not torch.equal(before[k], t) for k, t in m.state_dict().items())


def test_alternation_updates_only_active_policy(cfg, video):
    tr = PRLVSTrainer(cfg, seed=0)
    assert [tr.active_policy(j) for j in range(5)] == ["horizontal", "horizontal", "vertical", "vertical", "horizontal"]
    h0, v0 = snapshot(tr.h_policy), snapshot(tr.v_policy)
    stats = tr.train_step(video)
    assert stats["active"] == 0.0 and np.isfinite(stats["loss"])
    assert changed(h0, tr.h_policy) and not changed(v0, tr.v_policy)
    tr.train_step(video)
    h1, v1 = snapshot(tr.h_policy), snapshot(tr.v_policy)
    stats = tr.train_step(video)
    assert stats["active"] == 1.0
    assert changed(v1, tr.v_policy) and not changed(h1, tr.h_policy)


def test_summarise_is_deterministic_and_valid(cfg, video):
    tr = PRLVSTrainer(cfg, seed=0)
    a = tr.summarise(video, 123)
    b = tr.summarise(video, 123)
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[0], b[0])
    assert len(a[1]) == cfg.K and np.all(np.diff(a[1]) > 0) and a[2] <= cfg.T


def test_checkpoint_roundtrip(cfg, video, tmp_path):
    tr = PRLVSTrainer(cfg, seed=0)
    tr.train_step(video)
    tr.save(tmp_path / "c.pt", fold=0)
    other = PRLVSTrainer(cfg, seed=1)
    assert other.load(tmp_path / "c.pt") == {"fold": 0}
    for k, t in tr.h_policy.state_dict().items():
        assert torch.equal(t, other.h_policy.state_dict()[k])
    assert np.array_equal(tr.summarise(video, 5)[1], other.summarise(video, 5)[1])
    with pytest.raises(ValueError):
        PRLVSTrainer(Config(encoder="lstm" if cfg.encoder != "lstm" else "self_attention"), 0).load(tmp_path / "c.pt")


def test_kfold_splits_disjoint_and_complete():
    keys = [f"video_{i}" for i in range(1, 26)]
    splits = make_kfold_splits(keys, 5, 42)
    tests = [set(s["test_keys"]) for s in splits]
    assert sum(map(len, tests)) == 25 and set().union(*tests) == set(keys)
    for s in splits:
        assert not set(s["train_keys"]) & set(s["test_keys"]) and len(s["train_keys"]) + len(s["test_keys"]) == 25
    assert splits == make_kfold_splits(keys, 5, 42)


def test_committed_split_file_is_valid():
    splits = load_splits(ROOT / "splits/summe_5fold.json")
    assert len(splits) == 5
    assert len(set().union(*(set(s["test_keys"]) for s in splits))) == 25


def test_configs_load_and_differ_only_in_encoder():
    dicts = [load_config(ROOT / f"configs/{n}.yaml").to_dict() for n in ("prlvs_baseline", "prlvs_self_attention", "prlvs_cross_attention")]
    for d in dicts[1:]:
        diff = {k for k in d if d[k] != dicts[0][k]}
        assert diff == {"name", "encoder"}, diff
    with pytest.raises(KeyError):
        p = Path("/tmp/_bad_cfg.yaml")
        p.write_text(json.dumps({"bogus": 1}))
        load_config(p)


def test_config_coerces_yaml_scientific_notation(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("lr: 1e-4\nweight_decay: 1e-5\nepochs: '3'\n")
    cfg = load_config(p)
    assert cfg.lr == 1e-4 and isinstance(cfg.weight_decay, float) and cfg.epochs == 3


def test_batched_recompute_matches_stepwise(cfg, video):
    """Log-probs/values recomputed in one batch equal a per-step forward pass."""
    tr = PRLVSTrainer(cfg, seed=0)
    traj = rollout(tr.make_env(video), tr.h_policy, tr.v_policy, cfg.T, np.random.default_rng(0))
    for active in ("horizontal", "vertical"):
        lp, val = evaluate_actions(traj, tr.h_policy, tr.v_policy, active)
        assert lp.shape == (len(traj),) and val.shape == (len(traj),)
        for t in range(len(traj)):
            from src.models.encoders import Observation
            o = Observation(traj.feats[t], traj.positions[t], traj.video)
            if active == "horizontal":
                logits, v = tr.h_policy(o)
                ref = torch.log_softmax(logits, -1)[0, traj.a_h[t]]
            else:
                logits, v = tr.v_policy(o, torch.tensor([traj.a_h[t]]))
                ref = torch.log_softmax(logits, -1)[0, traj.a_v[t]]
            assert torch.allclose(lp[t], ref, atol=1e-5) and torch.allclose(val[t], v[0], atol=1e-5)


def test_masked_invalid_moves_run_full_episodes(video):
    import dataclasses

    from src.models.actor_critic import build_policies

    cfg = Config(name="mask", T=40, K=10, tau_l="20", mask_invalid=True)  # big moves: crossings are frequent
    h, v = build_policies(cfg)
    tr = PRLVSTrainer(cfg, 0)
    for seed in range(5):
        traj = rollout(tr.make_env(video), h, v, cfg.T, np.random.default_rng(seed), mask_invalid=True)
        assert len(traj) == cfg.T and not traj.done
        assert len(traj.v_masks) == cfg.T
        lp, _ = evaluate_actions(traj, h, v, "vertical")
        assert torch.isfinite(lp).all()  # no chosen action was masked
    _, final, steps = tr.summarise(video, 0)
    assert np.all(np.diff(final) > 0) and steps == cfg.T
    unmasked = dataclasses.replace(cfg, mask_invalid=False)
    ends = [len(rollout(PRLVSTrainer(unmasked, 0).make_env(video), h, v, 40, np.random.default_rng(s))) for s in range(5)]
    assert min(ends) < 40  # the paper's rule does end episodes early here
