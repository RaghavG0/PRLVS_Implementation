import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402
from src.data.dataset import Video  # noqa: E402


def make_video(n_steps: int = 60, dim: int = 1024, seed: int = 0, key: str = "video_1") -> Video:
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(n_steps, dim)).astype(np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    n_frames = n_steps * 15
    picks = np.arange(n_steps) * 15
    bounds = np.linspace(0, n_frames, 11, dtype=int)
    cps = np.stack([bounds[:-1], bounds[1:] - 1], axis=1)
    users = np.zeros((3, n_frames), dtype=np.float32)
    users[0, cps[2, 0] : cps[2, 1] + 1] = 1
    users[1, cps[5, 0] : cps[5, 1] + 1] = 1
    users[2, cps[7, 0] : cps[7, 1] + 1] = 1
    return Video(key, key, feats, rng.random(n_steps).astype(np.float32), users, cps, cps[:, 1] - cps[:, 0] + 1, n_frames, picks)


@pytest.fixture
def video():
    return make_video()


@pytest.fixture(params=["lstm", "self_attention", "cross_attention"])
def cfg(request):
    return Config(name=f"test_{request.param}", encoder=request.param, T=8, E_c=2, lr=1e-3)
