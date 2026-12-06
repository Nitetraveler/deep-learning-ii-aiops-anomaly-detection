#!/usr/bin/env python3
"""Export the frozen candidate and verify parity on validation data."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import onnx
import onnxruntime as ort

from common import FEATURES, WINDOW, Scaler, make_windows
from train_lstm_ae import LSTMAutoencoder, window_scores

root = Path("challenge/candidate")
out = Path("challenge/serve-v1.1")

c = json.load(open(root / "ae_config.json"))

model = LSTMAutoencoder(
    hidden=c["hidden"],
    latent=c["latent"],
)

model.load_state_dict(
    torch.load(
        root / "lstm_ae.pt",
        map_location="cpu",
        weights_only=True,
    )
)

model.eval()

torch.onnx.export(
    model,
    torch.zeros(1, WINDOW, len(FEATURES)),
    str(out / "lstm_ae.onnx"),
    input_names=["window"],
    output_names=["reconstruction"],
    dynamic_axes={
        "window": {0: "batch"},
        "reconstruction": {0: "batch"},
    },
    opset_version=17,
)

onnx.checker.check_model(
    onnx.load(out / "lstm_ae.onnx")
)

# Use normal validation data, not the test split.
val = pd.read_csv(
    "data/metrics.csv",
    skiprows=range(1, 14113),
    nrows=2016,
)

scaler = Scaler.load(str(root / "scaler.json"))

X = make_windows(
    scaler.transform(val[FEATURES].to_numpy()),
    WINDOW,
)[:512]

opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
opts.inter_op_num_threads = 1

sess = ort.InferenceSession(
    str(out / "lstm_ae.onnx"),
    sess_options=opts,
    providers=["CPUExecutionProvider"],
)

with torch.no_grad():
    pt = model(torch.from_numpy(X)).numpy()

ot = sess.run(None, {"window": X})[0]

rd = float(np.abs(pt - ot).max())

sd = float(np.abs(
    window_scores(X, pt, c["last_k"])
    - window_scores(X, ot, c["last_k"])
).max())

assert rd < 1e-4
assert sd < 1e-4

for n in [1, 8, 64, 512]:
    assert sess.run(
        None, {"window": X[:n]}
    )[0].shape == (n, WINDOW, len(FEATURES))

    print("PASS: Dynamic batch", n)

for name in ["scaler.json", "ae_config.json"]:
    shutil.copy(root / name, out / name)

json.dump({
    "version": "1.1",
    "recon_max_abs_diff": rd,
    "score_max_abs_diff": sd,
    "parity_data": "normal validation",
    "batch_size": len(X),
}, open("reports/challenge_onnx_parity.json", "w"), indent=2)

print("Reconstruction difference:", rd)
print("Score difference:", sd)
print("PASS: Candidate ONNX parity")
