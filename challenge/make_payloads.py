import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path("challenge/payloads")

df = pd.read_csv("data/metrics.csv")

features = [
    "cpu_pct",
    "mem_pct",
    "latency_ms",
    "error_rate",
]

events = json.load(open("data/anomalies.json"))

manifest = []

def save(name, end, label):
    w = df.iloc[end-59:end+1][features]

    assert w.shape == (60, 4)

    path = root / f"{name}.json"

    json.dump(
        {"window": w.values.tolist()},
        open(path, "w"),
    )

    manifest.append({
        "name": name,
        "path": str(path),
        "label": label,
        "end_row": int(end),
    })

for e in events:
    end = e["start"] + e["duration"] - 1
    save(e["type"], end, 1)

# Select windows containing exclusively normal points.
eligible = [
    i for i in range(16128 + 59, len(df))
    if df.is_anomaly.iloc[i-59:i+1].sum() == 0
]

rng = np.random.default_rng(42)

for n, end in enumerate(
    rng.choice(eligible, 20, replace=False), 1
):
    save(f"normal_{n:02d}", int(end), 0)

assert len(manifest) == 26

json.dump(
    manifest,
    open("challenge/payload_manifest.json", "w"),
    indent=2,
)

print("PASS: Six incident windows")
print("PASS: Twenty random normal windows")
