"""Download BVLC GoogLeNet (ONNX model zoo) and keep the graph up to the pool5 output.

    python scripts/fetch_googlenet.py model/googlenet_pool5.onnx
"""

import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

import onnx
from onnx import utils

URL = "https://huggingface.co/onnxmodelzoo/googlenet-12/resolve/e250b51e7ddb36527875fcf53416a7451f9eb8e3/googlenet-12.onnx"
SHA256 = "c99c507058eaf41de8723408fdda7db8325cb57f0a89f2ee07a716d6e963e14e"

out = Path(sys.argv[1] if len(sys.argv) > 1 else "model/googlenet_pool5.onnx")
out.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as d:
    full = Path(d) / "googlenet-12.onnx"
    urllib.request.urlretrieve(URL, full)
    digest = hashlib.sha256(full.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"checksum mismatch: {digest}")
    model = onnx.load(str(full))
    # make the batch dimension dynamic so several frames go through in one call
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    tmp = Path(d) / "dyn.onnx"
    onnx.save(model, str(tmp))
    utils.extract_model(str(tmp), str(out), ["data_0"], ["pool5/7x7_s1_1"])
    m = onnx.load(str(out))
    m.graph.output[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    del m.graph.value_info[:]  # stale shapes with batch 1; onnxruntime re-infers them
    onnx.checker.check_model(m)
    onnx.save(m, str(out))
print("wrote", out, out.stat().st_size // 1024, "KB")
