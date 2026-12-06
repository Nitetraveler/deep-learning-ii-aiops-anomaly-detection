#!/usr/bin/env python3
import json
import shutil
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import FEATURES, WINDOW, Scaler, load_splits, make_windows, set_seed
from train_lstm_ae import LSTMAutoencoder, window_scores

set_seed(42)

model = LSTMAutoencoder()
model.load_state_dict(
    torch.load(
        "models/lstm_ae.pt",
        map_location="cpu",
        weights_only=True,
    )
)
model.eval()

torch.onnx.export(
    model,
    torch.zeros(1, WINDOW, len(FEATURES)),
    "models/lstm_ae.onnx",
    input_names=["window"],
    output_names=["reconstruction"],
    dynamic_axes={
        "window": {0: "batch"},
        "reconstruction": {0: "batch"},
    },
    opset_version=17,
)

graph = onnx.load("models/lstm_ae.onnx")
onnx.checker.check_model(graph)

print("ONNX model is valid; ops:",
      sorted({n.op_type for n in graph.graph.node}))

_, _, test = load_splits()

scaler = Scaler.load("models/scaler.json")

X = make_windows(
    scaler.transform(test[FEATURES].to_numpy()),
    WINDOW,
)[:512]

opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
opts.inter_op_num_threads = 1

sess = ort.InferenceSession(
    "models/lstm_ae.onnx",
    sess_options=opts,
    providers=["CPUExecutionProvider"],
)

with torch.no_grad():
    rt = model(torch.from_numpy(X)).numpy()

t0 = time.perf_counter()
ro = sess.run(None, {"window": X})[0]
ms = (time.perf_counter() - t0) * 1000

recon_diff = float(np.abs(rt - ro).max())

score_diff = float(
    np.abs(window_scores(X, rt) - window_scores(X, ro)).max()
)

print(f"max |reconstruction diff| = {recon_diff:.2e}")
print(f"max |score diff| = {score_diff:.2e}")
print(f"ONNX Runtime batch of {len(X)} windows: {ms:.1f} ms")

assert recon_diff < 1e-4
assert score_diff < 1e-4

for n in (1, 8, 64, 512):
    out = sess.run(None, {"window": X[:n]})[0]
    assert out.shape == (n, WINDOW, len(FEATURES))
    print(f"PASS: Dynamic batch size {n}")

json.dump({
    "recon_max_abs_diff": recon_diff,
    "score_max_abs_diff": score_diff,
    "batch_size": len(X),
    "batch_inference_ms": ms,
}, open("reports/onnx_parity.json", "w"), indent=2)

for f in [
    "models/lstm_ae.onnx",
    "models/scaler.json",
    "models/ae_config.json",
]:
    shutil.copy(f, "serve/")

print("PASS: ONNX parity verified")
print("copied artefacts to serve/")
