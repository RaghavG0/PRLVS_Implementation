"""Export a trained PRLVS baseline checkpoint (PyTorch) to the NumPy weight file the service loads.

Run from the repository root with the research environment:
    python webapp/api/scripts/export_weights.py checkpoints/deploy/prlvs_baseline_all.pt webapp/api/model/prlvs_baseline_all.npz
"""

import sys

import numpy as np
import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
if ck["config"]["encoder"] != "lstm":
    sys.exit("only the LSTM baseline is supported by the NumPy runtime")
out = {}
for pol in ("h_policy", "v_policy"):
    sd = {k: v.detach().numpy().astype(np.float32) for k, v in ck[pol].items()}
    out[f"{pol}.w_ih"] = sd["encoder.lstm.weight_ih_l0"]
    out[f"{pol}.w_hh"] = sd["encoder.lstm.weight_hh_l0"]
    out[f"{pol}.bias"] = sd["encoder.lstm.bias_ih_l0"] + sd["encoder.lstm.bias_hh_l0"]
    out[f"{pol}.actor_w"] = sd["actor.weight"]
    out[f"{pol}.actor_b"] = sd["actor.bias"]
meta = ck.get("meta", {})
cfg = ck["config"]
out["meta.config"] = np.array(cfg["name"])
out["meta.lr"] = np.array(cfg["lr"])
out["meta.epochs"] = np.array(meta.get("epochs", cfg["epochs"]))
out["meta.seed"] = np.array(meta.get("seed", -1))
out["meta.train_videos"] = np.array(meta.get("videos", -1))
out["meta.git_commit"] = np.array(str(meta.get("git_commit", "unknown")))
np.savez(dst, **out)
print("wrote", dst)
