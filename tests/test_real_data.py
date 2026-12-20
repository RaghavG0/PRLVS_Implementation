"""Integration tests on the real SumMe features. Skipped when the h5 file is absent."""

from pathlib import Path

import numpy as np
import pytest

from src.config import load_config

ROOT = Path(__file__).resolve().parents[1]
H5 = ROOT / "data/eccv16_dataset_summe_google_pool5.h5"
pytestmark = pytest.mark.skipif(not H5.exists(), reason="SumMe h5 not downloaded")


def test_dataset_fields():
    from src.data.dataset import load_videos

    videos = load_videos(H5)
    assert len(videos) == 25
    v = videos["video_1"]
    assert v.features.shape == (300, 1024) and v.user_summary.shape[1] == v.n_frames
    assert v.n_frame_per_seg.sum() == v.n_frames
    assert np.allclose(np.linalg.norm(v.features, axis=1), 1.0, atol=1e-3)


def test_one_epoch_and_evaluation(tmp_path):
    from src.experiment import run_fold

    cfg = load_config(ROOT / "configs/prlvs_baseline.yaml", epochs=1, eval_inits=1)
    rec = run_fold(cfg, fold=0, seed=0, results_dir=tmp_path, checkpoint_dir=tmp_path)
    assert 0 <= rec["f_score"] <= 100 and len(rec["videos"]) == 5
    assert (tmp_path / "prlvs_baseline/seed0/fold0.json").exists()
