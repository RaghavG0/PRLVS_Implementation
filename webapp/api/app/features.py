"""GoogLeNet pool5 features with ONNX Runtime.

The model is BVLC GoogLeNet from the ONNX model zoo (huggingface.co/onnxmodelzoo/googlenet-12, Apache-2.0),
cut at the 'pool5/7x7_s1_1' node by scripts/fetch_googlenet.py. Preprocessing follows the Caffe model:
BGR, 224x224, per-channel mean subtracted, no scaling. Features are L2-normalised like the benchmark files.
"""

from __future__ import annotations

import numpy as np
import onnxruntime as ort

MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)


class FeatureExtractor:
    def __init__(self, model_path: str, threads: int = 1, batch: int = 8) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.batch = batch if isinstance(shape[0], str) or shape[0] is None else 1

    def __call__(self, frames_bgr: np.ndarray, progress=None) -> np.ndarray:
        """frames (n, 224, 224, 3) uint8 BGR -> (n, 1024) float32, L2-normalised."""
        out = []
        n = len(frames_bgr)
        for start in range(0, n, self.batch):
            x = frames_bgr[start : start + self.batch].astype(np.float32) - MEAN_BGR
            x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
            out.append(self.session.run(None, {self.input: x})[0].reshape(len(x), -1))
            if progress:
                progress(min(n, start + self.batch) / n)
        f = np.concatenate(out).astype(np.float32)
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
