#!/usr/bin/env python3
"""Final validation for the Deep Learning II lab."""
import json
import os
import subprocess
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

results = []


def check(name, fn):
    try:
        ok, msg = bool(fn()), ""
    except Exception as e:  # noqa: BLE001
        ok, msg = False, f"  ({type(e).__name__}: {e})"
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}{msg}")


def jl(p):
    return json.load(open(p))


def post(path):
    req = urllib.request.Request("http://localhost:8080/score", data=open(path, "rb").read(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=5).read())


def t1():
    ev = pd.read_csv("data/events.csv")
    gt = pd.read_csv("data/ground_truth_sequences.csv")
    m = ev.merge(gt, on="session_id", suffixes=("", "_gt"))
    return len(pd.read_csv("data/metrics.csv")) == 20160 and len(m) == 3000 and (m.events == m.events_gt).all()


def t2():
    from common import FEATURES, Scaler, load_splits, make_windows
    a = np.arange(20, dtype=float).reshape(10, 2)
    X, y = make_windows(a, 3, 2, 1)
    tr, _, _ = load_splits()
    s = Scaler.load("models/scaler.json")
    return (X.shape == (6, 3, 2) and y[0].tolist() == [7.0, 9.0] and X.dtype == np.float32
            and np.allclose(s.mean_, tr[FEATURES].to_numpy().mean(0)))


def t3():
    r = jl("reports/forecast.json")
    return (r["gru"]["params"] == 38725 and r["lstm"]["mae_ms"] < r["persistence"]["mae_ms"]
            and r["gru"]["mae_ms"] < r["persistence"]["mae_ms"])


def t4():
    r, c = jl("reports/ae_eval.json"), jl("models/ae_config.json")
    return r["events_detected"] >= 4 and c["threshold"] > 0 and c["window"] == 60


def t7_parity():
    r = jl("reports/onnx_parity.json")
    return os.path.exists("models/lstm_ae.onnx") and r["recon_max_abs_diff"] < 1e-4


def t7_container():
    out = subprocess.run(["sudo", "docker", "inspect", "-f", "{{.State.Running}}", "ae-scorer"],
                         capture_output=True, text=True).stdout.strip()
    h = json.loads(urllib.request.urlopen("http://localhost:8080/health", timeout=5).read())
    return out == "true" and h["status"] == "ok"


def t7_decisions():
    return (post("serve/payload_spike.json")["anomaly"] is True
            and post("serve/payload_errors.json")["top_feature"] == "error_rate"
            and post("serve/payload_normal.json")["anomaly"] is False)


def t7_422():
    try:
        post("serve/payload_bad.json")
        return False
    except urllib.error.HTTPError as e:
        return e.code == 422


check("Task 1: telemetry generated and logs parsed exactly", t1)
check("Task 2: make_windows correct, scaler fitted on train only", t2)
check("Task 3: LSTM and GRU beat persistence, GRU has 38725 params", t3)
check("Task 4: LSTM-AE detects >= 4/6 incidents, config saved", t4)
check("Task 5: DeepLog test F1 >= 0.80",
      lambda: jl("reports/deeplog.json")["f1"] >= 0.80)
check("Task 6: Transformer test F1 >= 0.90 and mask invariant",
      lambda: jl("reports/transformer.json")["f1"] >= 0.90
      and jl("reports/transformer.json")["mask_invariance_max_diff"] < 1e-4)
check("Task 7: ONNX export valid with PyTorch parity", t7_parity)
check("Task 7: scorer container running and healthy", t7_container)
check("Task 7: API flags spike/errors, passes normal", t7_decisions)
check("Task 7: API rejects malformed window with 422", t7_422)
print(f"\n{sum(results)}/{len(results)} checks passed")
