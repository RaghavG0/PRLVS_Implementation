import torch

from src.models.actor_critic import build_policies
from src.models.encoders import Observation
from src.models.temporal_attention import AttentionBlock, sinusoidal_encoding


def obs(k=10, n=40, d=1024, positions=None):
    pos = torch.tensor(positions if positions is not None else list(range(0, 4 * k, 4)), dtype=torch.float32)
    return Observation(torch.randn(1, k, d), pos.unsqueeze(0), torch.randn(1, n, d))


def test_policy_shapes(cfg):
    h, v = build_policies(cfg)
    o = obs()
    logits, value = h(o)
    assert logits.shape == (1, 10) and value.shape == (1,)
    v_logits, v_value = v(o, torch.tensor([3]))
    assert v_logits.shape == (1, 4) and v_value.shape == (1,)
    assert torch.isfinite(logits).all() and torch.isfinite(v_logits).all()


def test_vertical_policy_depends_on_anchor(cfg):
    _, v = build_policies(cfg)
    o = obs()
    assert not torch.allclose(v(o, torch.tensor([0]))[0], v(o, torch.tensor([9]))[0])


def test_gradients_reach_every_parameter(cfg):
    h, v = build_policies(cfg)
    o = obs()
    logits, value = h(o)
    v_logits, v_value = v(o, torch.tensor([2]))
    (logits.sum() + value.sum() + v_logits.sum() + v_value.sum()).backward()
    for name, p in list(h.named_parameters()) + list(v.named_parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_attention_weights_are_distributions():
    block = AttentionBlock(32, 4, 64)
    cross = AttentionBlock(32, 4, 64, cross=True)
    x = torch.randn(1, 6, 32)
    ctx = torch.randn(1, 20, 32)
    assert block(x).shape == (1, 6, 32)
    assert torch.allclose(block.last_weights.sum(-1), torch.ones(1, 6), atol=1e-5)
    assert cross(x, ctx).shape == (1, 6, 32)
    assert cross.last_weights.shape == (1, 6, 20)
    assert torch.allclose(cross.last_weights.sum(-1), torch.ones(1, 6), atol=1e-5)
    dup = torch.ones(1, 6, 32)
    assert torch.isfinite(block(dup)).all()


def test_position_encoding_uses_frame_index():
    a = sinusoidal_encoding(torch.tensor([[0.0, 5.0]]), 16)
    b = sinusoidal_encoding(torch.tensor([[0.0, 50.0]]), 16)
    assert a.shape == (1, 2, 16) and torch.allclose(a[0, 0], b[0, 0]) and not torch.allclose(a[0, 1], b[0, 1])


def test_attention_encoders_see_positions():
    from src.config import Config

    for enc in ("self_attention", "cross_attention"):
        torch.manual_seed(0)
        h, _ = build_policies(Config(encoder=enc))
        o1 = obs(positions=[0, 4, 8, 12, 16, 20, 24, 28, 32, 36])
        o2 = Observation(o1.feats, torch.tensor([[0.0, 1, 2, 3, 4, 5, 6, 7, 8, 30]]), o1.video)
        assert not torch.allclose(h(o1)[0], h(o2)[0]), enc
    # the LSTM baseline ignores positions by design (paper state = features only)
    h, _ = build_policies(Config(encoder="lstm"))
    o1 = obs()
    o2 = Observation(o1.feats, o1.positions * 2, o1.video)
    assert torch.allclose(h(o1)[0], h(o2)[0])


def test_cross_attention_cache_is_invalidated_by_updates():
    from src.config import Config

    torch.manual_seed(0)
    h, _ = build_policies(Config(encoder="cross_attention"))
    o = obs()
    with torch.no_grad():
        a = h(o)[0]
        assert torch.allclose(a, h(o)[0])  # cached path equals fresh path
        h.encoder.proj.weight.add_(0.01)  # in-place change, like an optimiser step
        b = h(o)[0]
    with torch.enable_grad():
        c = h(o)[0]
    assert not torch.allclose(a, b) and torch.allclose(b, c, atol=1e-6)
    o2 = Observation(o.feats, o.positions, torch.randn(1, 40, 1024))  # different video, same shape
    with torch.no_grad():
        assert not torch.allclose(h(o2)[0], b)


def test_lookahead_policies_shapes_and_candidate_order():
    import torch

    from src.config import Config
    from src.models.actor_critic import build_policies
    from src.models.encoders import Observation
    from src.models.lookahead import candidate_positions

    pos = torch.tensor([[0.0, 10.0, 99.0]])
    c = candidate_positions(pos, 100, "n_over_50", 1)  # tau_l = 2
    assert c[0, 1].tolist() == [8, 12, 9, 11] and c[0, 0, 0] == 0 and c[0, 2, 1] == 99  # clipped at the ends

    cfg = Config(lookahead=True, K=3, feat_dim=16, hidden_dim=8, attn_heads=2)
    h, v = build_policies(cfg)
    video = torch.randn(1, 100, 16)
    obs = Observation(feats=video[:, [0, 10, 99]].repeat(5, 1, 1), positions=pos.repeat(5, 1), video=video)
    hl, hv = h(obs)
    vl, vv = v(obs, torch.tensor([1, 0, 2, 1, 1]))
    assert hl.shape == (5, 3) and hv.shape == (5,) and vl.shape == (5, 4) and vv.shape == (5,)


def test_aux_importance_loss_trains_importance_head(video):
    import numpy as np

    from src.config import Config
    from src.rl.trainer import PRLVSTrainer

    cfg = Config(name="aux", lookahead=True, aux_importance=1.0, T=6, E_c=1, lr=1e-3, r_h_mode="f_score", r_v_mode="f_score")
    tr = PRLVSTrainer(cfg, 0)
    losses = [tr.train_step(video)["aux_loss"] for _ in range(30)]
    assert losses[0] > 0 and np.mean(losses[-5:]) < losses[0]
    assert Config(name="plain", lookahead=True).lookahead  # no aux head unless asked
    from src.models.actor_critic import build_policies
    h, _ = build_policies(Config(name="plain", lookahead=True))
    assert h.cand_enc.imp is None


def test_importance_guided_policy_follows_pretrained_head(video):
    import numpy as np
    import torch

    from src.config import Config
    from src.rl.trainer import PRLVSTrainer

    cfg = Config(name="guided", lookahead=True, aux_importance=1.0, guided_beta=50.0, pretrain_importance_updates=200,
                 mask_invalid=True, T=10, r_h_mode="f_score", r_v_mode="f_score")
    tr = PRLVSTrainer(cfg, 0)
    losses = tr.pretrain_importance([video], 200)
    assert np.mean(losses[-20:]) < np.mean(losses[:20])
    env = tr.make_env(video, training=False)
    obs = env.reset(np.random.default_rng(0))
    with torch.no_grad():
        h_logits, _ = tr.h_policy(obs)
        v_logits, _ = tr.v_policy(obs, h_logits.argmax(-1))
        sel, cand = tr.v_policy.cand_enc(obs.feats, obs.positions, obs.video)
        a = int(h_logits.argmax())
        gains = tr.v_policy.cand_enc.gains(sel[0, a], cand[0, a])
    assert v_logits.shape == (1, 4) and h_logits.shape == (1, cfg.K)
    assert int(v_logits.argmax()) == int(gains.argmax())  # large beta: the move with the best predicted gain wins
    _, final, steps = tr.summarise(video, 0)
    assert np.all(np.diff(final) > 0)
