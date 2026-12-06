#!/usr/bin/env python3
"""Generate synthetic AIOps telemetry: service metrics + application logs."""
import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
os.makedirs("data", exist_ok=True)

N = 14 * 1440
t = np.arange(N)
daily = np.sin(2 * np.pi * t / 1440 - np.pi / 2)
weekly = np.sin(2 * np.pi * t / (7 * 1440))

cpu = 40 + 18 * daily + 4 * weekly + rng.normal(0, 2.0, N)
mem = 60 + 6 * np.sin(2 * np.pi * t / 1440) + rng.normal(0, 1.0, N)
lat = 120 + 1.2 * (cpu - 40) + rng.normal(0, 4.0, N)
err = np.clip(1.0 + 0.03 * (cpu - 40) + rng.normal(0, 0.15, N), 0, None)

labels = np.zeros(N, dtype=int)
kinds = np.array([""] * N, dtype=object)

ANOMALIES = [
    {"type": "latency_spike", "start": 16400, "duration": 20},
    {"type": "cpu_saturation", "start": 16900, "duration": 30},
    {"type": "error_burst", "start": 17500, "duration": 15},
    {"type": "memory_leak", "start": 18200, "duration": 60},
    {"type": "latency_shift", "start": 18900, "duration": 45},
    {"type": "cpu_latency_decouple", "start": 19500, "duration": 30},
]

for a in ANOMALIES:
    s, d = a["start"], a["duration"]
    sl = slice(s, s + d)

    if a["type"] == "latency_spike":
        lat[sl] += 150
    elif a["type"] == "cpu_saturation":
        cpu[sl] = 97 + rng.normal(0, 1.0, d)
        lat[sl] += 80
    elif a["type"] == "error_burst":
        err[sl] += 6
    elif a["type"] == "memory_leak":
        mem[sl] += np.linspace(0, 30, d)
    elif a["type"] == "latency_shift":
        lat[sl] += 40
    elif a["type"] == "cpu_latency_decouple":
        cpu[sl] += 30

    labels[sl] = 1
    kinds[sl] = a["type"]

cpu = np.clip(cpu, 0, 100)

metrics = pd.DataFrame({
    "timestamp": pd.date_range("2024-03-01", periods=N, freq="min"),
    "cpu_pct": cpu.round(3),
    "mem_pct": mem.round(3),
    "latency_ms": lat.round(3),
    "error_rate": err.round(4),
    "is_anomaly": labels,
    "anomaly_type": kinds,
})

metrics.to_csv("data/metrics.csv", index=False)

with open("data/anomalies.json", "w") as f:
    json.dump(ANOMALIES, f, indent=2)

TEMPLATES = {
    1: ("INFO", "Connection opened from {ip}"),
    2: ("INFO", "User {user} authenticated"),
    3: ("INFO", "Read {n} bytes from block {blk}"),
    4: ("INFO", "Wrote {n} bytes to block {blk}"),
    5: ("DEBUG", "Cache hit for key {key}"),
    6: ("INFO", "Transaction {tx} committed"),
    7: ("INFO", "Connection closed after {ms} ms"),
    8: ("WARN", "Retrying operation attempt {k}"),
    9: ("WARN", "Authentication failed for user {user}"),
    10: ("ERROR", "Operation timed out after {ms} ms"),
    11: ("ERROR", "Disk I/O error on device {dev}"),
    12: ("ERROR", "Checksum mismatch on block {blk}"),
}

def render(eid):
    lvl, tpl = TEMPLATES[eid]
    msg = tpl.format(
        ip=f"10.{rng.integers(0, 256)}.{rng.integers(0, 256)}.{rng.integers(1, 255)}",
        user=f"user{rng.integers(1, 500)}",
        n=int(rng.integers(64, 65536)),
        blk=f"blk_{rng.integers(10**6, 10**7)}",
        key=f"k{int(rng.integers(0, 10000)):04d}",
        tx=f"tx{rng.integers(0, 10**6)}",
        ms=int(rng.integers(5, 30000)),
        k=int(rng.integers(1, 4)),
        dev="sd" + "abc"[int(rng.integers(0, 3))],
    )
    return lvl, msg

def normal_body():
    seq = [1, 2]
    for _ in range(int(rng.integers(3, 11))):
        op = 3 if rng.random() < 0.6 else 4
        seq.append(op)
        if rng.random() < 0.02:
            seq += [8, op]
        if op == 3 and rng.random() < 0.3:
            seq.append(5)
    return seq

def normal_session():
    return normal_body() + [6, 7]

def anomalous_session(kind):
    s = normal_body()

    if kind == "auth_failure":
        s[1] = 9
        return s + [6, 7]

    if kind == "timeout":
        cut = int(rng.integers(3, len(s)))
        return s[:cut] + [10, 7]

    if kind == "disk_error":
        pos = int(rng.integers(3, len(s)))
        return s[:pos] + [11, 8] + s[pos:] + [6, 7]

    if kind == "checksum":
        return s + [12, 7]

    if kind == "out_of_order":
        return [1, 2, 6] + s[2:] + [7]

    raise ValueError(kind)

KINDS = [
    "auth_failure",
    "timeout",
    "disk_error",
    "checksum",
    "out_of_order",
]

N_SESS, N_ANOM = 3000, 240
anom_idx = rng.choice(N_SESS, N_ANOM, replace=False)

kind_of = {
    int(i): KINDS[j % len(KINDS)]
    for j, i in enumerate(anom_idx)
}

base = datetime(2024, 3, 1)
records, truth, labels_rows = [], [], []

for i in range(N_SESS):
    sid = f"sess-{i:06d}"
    kind = kind_of.get(i, "normal")
    seq = normal_session() if kind == "normal" else anomalous_session(kind)
    ts = rng.uniform(0, 86400)

    for eid in seq:
        ts += rng.uniform(0.01, 2.0)
        lvl, msg = render(eid)
        records.append((ts, sid, lvl, msg))

    truth.append((sid, " ".join(map(str, seq))))
    labels_rows.append((sid, int(kind != "normal"), kind))

records.sort(key=lambda r: r[0])

with open("data/app.log", "w") as fh:
    for ts, sid, lvl, msg in records:
        stamp = (base + timedelta(seconds=ts)).strftime(
            "%Y-%m-%dT%H:%M:%S.%f"
        )[:-3]
        fh.write(f"{stamp} {lvl} [{sid}] {msg}\n")

pd.DataFrame(
    truth, columns=["session_id", "events"]
).to_csv("data/ground_truth_sequences.csv", index=False)

pd.DataFrame(
    labels_rows, columns=["session_id", "label", "kind"]
).to_csv("data/session_labels.csv", index=False)

print(f"metrics: {N} rows, {labels.sum()} anomalous points in {len(ANOMALIES)} incidents -> data/metrics.csv")
print(f"logs:    {N_SESS} sessions ({N_ANOM} anomalous), {len(records)} lines -> data/app.log")
