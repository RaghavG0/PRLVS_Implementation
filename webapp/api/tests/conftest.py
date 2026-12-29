import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_video(path: Path, seconds: float, audio: bool = True) -> Path:
    """A synthetic clip whose content changes every few seconds (colour bars, then noise, then a test pattern)."""
    third = seconds / 3
    v = (
        f"testsrc2=size=320x240:rate=30:duration={third}[a];"
        f"mandelbrot=size=320x240:rate=30,trim=duration={third}[b];"
        f"smptebars=size=320x240:rate=30:duration={third}[c];[a][b][c]concat=n=3:v=1:a=0[v]"
    )
    cmd = ["ffmpeg", "-v", "error", "-y", "-filter_complex", v, "-map", "[v]"]
    if audio:
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
               "-filter_complex", v, "-map", "[v]", "-map", "0:a", "-c:a", "aac"]
    subprocess.run(cmd + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-t", str(seconds), str(path)], check=True)
    return path


@pytest.fixture(scope="session")
def clip20(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("v") / "clip20.mp4", 20)


@pytest.fixture(scope="session")
def models_present():
    g = ROOT / "model" / "googlenet_pool5.onnx"
    w = ROOT / "model" / "prlvs_baseline_all.npz"
    if not (g.exists() and w.exists()):
        pytest.skip("model files missing: run scripts/fetch_googlenet.py and add the PRLVS weights")
    return g, w
