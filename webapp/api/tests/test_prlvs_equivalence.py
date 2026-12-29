"""The NumPy runtime must make exactly the same decisions as the PyTorch research code."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
torch = pytest.importorskip("torch")
sys.path.insert(0, str(REPO))


def test_numpy_policy_matches_pytorch(tmp_path):
    from src.config import load_config
    from src.rl.trainer import PRLVSTrainer

    from app.prlvs import PRLVSModel

    cfg = load_config(REPO / "configs" / "prlvs_baseline.yaml")
    trainer = PRLVSTrainer(cfg, seed=3)
    # make the untrained policies opinionated so the greedy path is non-trivial
    with torch.no_grad():
        for p in list(trainer.h_policy.parameters()) + list(trainer.v_policy.parameters()):
            p.add_(0.05 * torch.randn_like(p))
    ckpt = tmp_path / "m.pt"
    trainer.save(ckpt, seed=3, epochs=0)
    npz = tmp_path / "m.npz"
    import subprocess
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "export_weights.py"), str(ckpt), str(npz)], check=True)

    model = PRLVSModel(str(npz))
    rng = np.random.default_rng(0)
    for n in (40, 121, 300):
        feats = rng.normal(size=(n, 1024)).astype(np.float32)
        feats /= np.linalg.norm(feats, axis=1, keepdims=True)

        class V:  # minimal stand-in for src.data.dataset.Video
            features = feats
            key = "x"

        for seed in range(5):
            init_t, final_t, steps_t = trainer.summarise(V, seed)
            out = model.summarise(feats, seed=seed)
            assert out["initial"] == init_t.tolist()
            assert out["final"] == final_t.tolist()
            assert out["steps"] == steps_t
