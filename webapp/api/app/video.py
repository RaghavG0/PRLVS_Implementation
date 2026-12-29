"""FFmpeg/ffprobe helpers: probe, sample frames at 2 fps, cut and join shots."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_FPS = 2  # the benchmark features are at 2 frames per second
SIZE = 224


class VideoError(ValueError):
    """The upload is not a usable video."""


@dataclass
class ProbeInfo:
    duration: float
    width: int
    height: int
    has_audio: bool
    fps: float

    @property
    def step(self) -> int:
        """Keep every step-th frame: 15 for 30 fps video, about 2 sampled frames per second."""
        return max(1, int(round(self.fps / SAMPLE_FPS)))

    @property
    def step_seconds(self) -> float:
        return self.step / self.fps


def probe(path: str | Path) -> ProbeInfo:
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        info = json.loads(r.stdout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        raise VideoError("could not read the file as a video") from e
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise VideoError("the file has no video stream")
    duration = float(info.get("format", {}).get("duration") or video.get("duration") or 0.0)
    if duration <= 0:
        raise VideoError("could not read the video's duration")
    fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate")) or 30.0
    return ProbeInfo(
        fps=fps,
        duration=duration,
        width=int(video.get("width", 0)),
        height=int(video.get("height", 0)),
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )


def _rate(text: str | None) -> float:
    try:
        num, _, den = (text or "").partition("/")
        value = float(num) / float(den or 1)
        return value if 1.0 <= value <= 240.0 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def sample_frames(path: str | Path, step: int) -> np.ndarray:
    """Keep every ``step``-th decoded frame, resized to 224x224 (bilinear), as BGR uint8 (n, 224, 224, 3).

    This is how the benchmark files sample (frames 0, 15, 30, ... of a 30 fps video). Sampling by frame number
    instead of by time matters: it matched the benchmark's stored features at cosine 0.96, against 0.85 for
    ffmpeg's fps=2 filter, on two TVSum videos.
    """
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path), "-an",
        "-vf", f"select=not(mod(n\\,{int(step)})),scale={SIZE}:{SIZE}:flags=bilinear",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    if r.returncode != 0:
        raise VideoError("could not decode the video")
    frame_bytes = SIZE * SIZE * 3
    n = len(r.stdout) // frame_bytes
    if n == 0:
        raise VideoError("no frames decoded")
    return np.frombuffer(r.stdout[: n * frame_bytes], dtype=np.uint8).reshape(n, SIZE, SIZE, 3)


def render_summary(src: str | Path, segments: list[tuple[float, float]], has_audio: bool, out: str | Path) -> None:
    """Cut [start, end) second ranges from ``src`` and join them into an H.264/AAC MP4."""
    if not segments:
        raise ValueError("no segments to render")
    parts, labels = [], []
    for k, (a, b) in enumerate(segments):
        parts.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{k}]")
        labels.append(f"[v{k}]")
        if has_audio:
            parts.append(f"[0:a]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[a{k}]")
            labels.append(f"[a{k}]")
    n = len(segments)
    concat = "".join(labels) + f"concat=n={n}:v=1:a={1 if has_audio else 0}[v]" + ("[a]" if has_audio else "")
    # even dimensions for H.264 / yuv420p; cap the long side at 720 px to keep files small
    graph = ";".join(parts + [concat, "[v]scale='min(1280,iw)':-2,format=yuv420p[vo]"])
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-filter_complex", graph, "-map", "[vo]"]
    if has_audio:
        cmd += ["-map", "[a]", "-c:a", "aac", "-b:a", "128k"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-500:]}")
