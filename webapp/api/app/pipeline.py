"""End-to-end summarisation: video file -> PRLVS key frames -> clips around them -> summary MP4."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import video as vid
from .features import FeatureExtractor
from .kts import default_segments, segment
from .prlvs import PRLVSModel

MIN_CLIP_SECONDS = 1.5  # shorter clips flash by too fast to follow
MAX_CLIP_SECONDS = 4.0


def _clusters(key_t, spans, length):
    """Group key frames that lie in the same scene and within ``length`` seconds of the group's first frame."""
    def scene_of(t):
        return next((i for i, (a, b) in enumerate(spans) if a <= t < b), len(spans) - 1)

    groups = []
    for t in sorted(key_t):
        sc = scene_of(t)
        if groups and groups[-1]["scene"] == sc and t - groups[-1]["keys"][0] < length:
            groups[-1]["keys"].append(t)
        else:
            groups.append({"scene": sc, "keys": [t]})
    return groups


def select_clips(key_t, spans, budget_s, min_len=MIN_CLIP_SECONDS, max_len=MAX_CLIP_SECONDS):
    """Turn PRLVS key frames into a summary made of short clips centred on them.

    1. Key frames in the same scene (KTS shot) that are close together are merged into one group.
    2. Clip length L = budget / number of groups, kept between 1.5 s and 4 s.
    3. Groups are ranked by how many key frames they hold (ties: earlier first); the top ones that fit the
       budget each get a clip of length L centred on the group, moved if needed so it stays inside its scene.
       The last clip is shortened so the total matches the budget.
    4. Clips are played in time order.
    Deterministic. This only decides what the web app plays; the research evaluation (whole shots + knapsack)
    in src/evaluation is unchanged.
    """
    key_t = [float(t) for t in key_t]
    budget_s = float(budget_s)
    groups = _clusters(key_t, spans, 2.0)
    length = min(max_len, max(min_len, budget_s / len(groups)))
    groups = _clusters(key_t, spans, length)
    length = min(max_len, max(min_len, budget_s / len(groups)))
    ranked = sorted(groups, key=lambda g: (-len(g["keys"]), g["keys"][0]))

    clips, left = [], budget_s
    for g in ranked:
        if left < 0.5:
            break
        a, b = spans[g["scene"]]
        size = min(length, left, b - a)
        centre = (g["keys"][0] + g["keys"][-1]) / 2
        start = min(max(a, centre - size / 2), b - size)
        clips.append({"start": start, "end": start + size, "scene": g["scene"], "keyframes": len(g["keys"])})
        left -= size
    clips.sort(key=lambda c: c["start"])
    for prev, cur in zip(clips, clips[1:]):  # two groups pushed together inside one scene: no overlap
        if cur["start"] < prev["end"]:
            cur["start"] = prev["end"]
    return [c for c in clips if c["end"] - c["start"] > 0.05]


class Summariser:
    def __init__(self, googlenet_path: str, weights_path: str, budget: float = 0.15, threads: int = 1, seed: int = 0) -> None:
        self.features = FeatureExtractor(googlenet_path, threads=threads)
        self.model = PRLVSModel(weights_path)
        self.budget = budget
        self.seed = seed

    def run(self, src: str | Path, out: str | Path, info: vid.ProbeInfo, progress: Callable[[str, float], None] | None = None) -> dict:
        report = progress or (lambda stage, frac: None)
        timings = {}

        t = time.perf_counter()
        report("sampling frames", 0.0)
        frames = vid.sample_frames(src, info.step)
        step_s = info.step_seconds
        timings["sample"] = time.perf_counter() - t

        t = time.perf_counter()
        feats = self.features(frames, progress=lambda f: report("extracting features", f))
        timings["features"] = time.perf_counter() - t
        n = len(feats)

        t = time.perf_counter()
        report("finding shots", 0.0)
        shots = segment(feats, default_segments(n))
        timings["shots"] = time.perf_counter() - t

        t = time.perf_counter()
        report("running PRLVS", 0.0)
        res = self.model.summarise(feats, seed=self.seed)
        timings["prlvs"] = time.perf_counter() - t

        # key frames -> short clips spread across the video (see select_clips)
        spans = [(a * step_s, min(info.duration, (b + 1) * step_s)) for a, b in shots]
        spans[-1] = (spans[-1][0], info.duration)  # the last shot runs to the end of the video
        key_t = [(i + 0.5) * step_s for i in res["final"]]
        clips = select_clips(key_t, spans, self.budget * info.duration)
        segments = [(c["start"], c["end"]) for c in clips]
        per_scene = np.bincount([c["scene"] for c in clips], minlength=len(spans))

        t = time.perf_counter()
        report("rendering summary", 0.0)
        vid.render_summary(src, segments, info.has_audio, out)
        timings["render"] = time.perf_counter() - t

        changed = len(set(res["initial"]) ^ set(res["final"])) // 2
        return {
            "input_seconds": round(info.duration, 2),
            "sampled_frames": n,
            "shots": [{"start": round(a, 2), "end": round(b, 2), "score": 0.0, "chosen": bool(per_scene[i])}
                      for i, (a, b) in enumerate(spans)],
            "clips": [{"start": round(c["start"], 2), "end": round(c["end"], 2), "keyframes": c["keyframes"]} for c in clips],
            "keyframes_start": [round(i * step_s, 1) for i in res["initial"]],
            "keyframes_final": [round(i * step_s, 1) for i in res["final"]],
            "frames_changed": changed,
            "policy_steps": res["steps"],
            "summary_seconds": round(sum(e - s for s, e in segments), 2),
            "budget": self.budget,
            "timings": {k: round(v, 2) for k, v in timings.items()},
        }
