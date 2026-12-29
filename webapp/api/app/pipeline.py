"""End-to-end summarisation: video file -> PRLVS key frames -> shots -> summary MP4."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import video as vid
from .features import FeatureExtractor
from .kts import default_segments, segment
from .knapsack import knapsack
from .prlvs import PRLVSModel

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

        # key frames -> per-step scores -> mean score per shot -> knapsack on shot length (centiseconds)
        score = np.zeros(n)
        score[res["final"]] = 1.0
        spans = [(a * step_s, min(info.duration, (b + 1) * step_s)) for a, b in shots]
        spans[-1] = (spans[-1][0], info.duration)  # the last shot runs to the end of the video
        values = [float(score[a : b + 1].mean()) for a, b in shots]
        weights = [max(1, int(round((e - s) * 100))) for s, e in spans]
        capacity = int(self.budget * info.duration * 100)
        chosen = knapsack(values, weights, capacity)
        if not chosen:  # every shot is longer than the budget: keep the best one, trimmed
            best = int(np.argmax(values))
            s, _ = spans[best]
            spans[best] = (s, s + self.budget * info.duration)
            chosen = [best]
        segments = [spans[i] for i in chosen]

        t = time.perf_counter()
        report("rendering summary", 0.0)
        vid.render_summary(src, segments, info.has_audio, out)
        timings["render"] = time.perf_counter() - t

        changed = len(set(res["initial"]) ^ set(res["final"])) // 2
        return {
            "input_seconds": round(info.duration, 2),
            "sampled_frames": n,
            "shots": [{"start": round(s, 2), "end": round(e, 2), "score": round(v, 3), "chosen": i in chosen}
                      for i, ((s, e), v) in enumerate(zip(spans, values))],
            "keyframes_start": [round(i * step_s, 1) for i in res["initial"]],
            "keyframes_final": [round(i * step_s, 1) for i in res["final"]],
            "frames_changed": changed,
            "policy_steps": res["steps"],
            "summary_seconds": round(sum(e - s for s, e in segments), 2),
            "budget": self.budget,
            "timings": {k: round(v, 2) for k, v in timings.items()},
        }
