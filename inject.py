#!/usr/bin/env python3
"""Generate synthetic validation incidents without using test telemetry."""
import json

import numpy as np
import pandas as pd

from common import FEATURES

rng = np.random.default_rng(2026)

# Read only the original validation rows.
df = pd.read_csv(
    "data/metrics.csv",
    skiprows=range(1, 14113),
    nrows=2016,
)

assert len(df) == 2016
assert df["is_anomaly"].sum() == 0

df = df.copy()
df["is_anomaly"] = 0
df["anomaly_type"] = "normal"

std = df[FEATURES].std()

designs = [
    ("synthetic_latency_spike", "latency_ms", "spike"),
    ("synthetic_cpu_shift", "cpu_pct", "shift"),
    ("synthetic_error_burst", "error_rate", "spike"),
    ("synthetic_memory_ramp", "mem_pct", "ramp"),
    ("synthetic_latency_shift", "latency_ms", "shift"),
    ("synthetic_cpu_ramp", "cpu_pct", "ramp"),
]

events = []

for i, (kind, feature, shape) in enumerate(designs):
    start = int(rng.integers(
        100 + i * 300,
        180 + i * 300,
    ))

    duration = int(rng.integers(20, 46))
    magnitude = float(rng.uniform(4.0, 9.0))

    end = start + duration

    if shape == "ramp":
        signal = np.linspace(0, magnitude, duration)
    elif shape == "spike":
        signal = rng.uniform(
            magnitude * 0.8,
            magnitude * 1.2,
            duration,
        )
    else:
        signal = np.full(duration, magnitude)

    df.loc[start:end-1, feature] += signal * std[feature]

    df.loc[start:end-1, "is_anomaly"] = 1
    df.loc[start:end-1, "anomaly_type"] = kind

    events.append({
        "type": kind,
        "feature": feature,
        "shape": shape,
        "start": start,
        "duration": duration,
        "magnitude_std": magnitude,
    })

    print(
        f"{kind}: start={start}, duration={duration}, "
        f"magnitude={magnitude:.2f} std"
    )

df.to_csv("data/val_injected.csv", index=False)

with open("data/val_injected_events.json", "w") as f:
    json.dump(events, f, indent=2)

assert len(events) == 6
assert df["is_anomaly"].sum() == sum(
    e["duration"] for e in events
)

print("PASS: Six synthetic incidents generated")
print("PASS: Validation-only source")
print("PASS: Injected points:", int(df["is_anomaly"].sum()))
