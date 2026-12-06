#!/usr/bin/env python3
"""Evaluate the frozen candidate once on the real test split."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import precision_recall_fscore_support

from common import FEATURES, WINDOW, Scaler, make_windows, predict
from train_lstm_ae import LSTMAutoencoder, window_scores, flag_runs

out = Path("reports/challenge_candidate_eval.json")

if out.exists():
    raise SystemExit("STOP: Candidate test evaluation already exists")

root = Path("challenge/candidate")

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

scaler = Scaler.load(str(root / "scaler.json"))

test = pd.read_csv(
    "data/metrics.csv",
    skiprows=range(1, 16129),
)

assert len(test) == 4032
assert test.is_anomaly.sum() == 200

X = make_windows(
    scaler.transform(test[FEATURES].to_numpy()),
    WINDOW,
)

scores = window_scores(
    X, predict(model, X), c["last_k"]
)

point_score = np.zeros(len(test))
point_score[WINDOW-1:] = scores

flags = point_score > c["threshold"]

labels = test.is_anomaly.to_numpy()

p, r, f, _ = precision_recall_fscore_support(
    labels[WINDOW-1:],
    flags[WINDOW-1:],
    average="binary",
    zero_division=0,
)

events = []

for a in json.load(open("data/anomalies.json")):
    s = a["start"] - 16128
    e = s + a["duration"]

    hits = np.flatnonzero(flags[s:e])

    events.append({
        "type": a["type"],
        "start": a["start"],
        "duration": a["duration"],
        "detected": bool(len(hits)),
        "delay_min": int(hits[0]) if len(hits) else None,
        "max_score": float(point_score[s:e].max()),
    })

false_alarms = sum(
    1 for s, e in flag_runs(flags)
    if labels[s:e].sum() == 0
)

result = {
    "version": "1.1",
    "threshold": c["threshold"],
    "q": c["q"],
    "precision": float(p),
    "recall": float(r),
    "f1": float(f),
    "events_detected": sum(e["detected"] for e in events),
    "events_total": len(events),
    "false_alarm_episodes": false_alarms,
    "per_event": events,
}

json.dump(result, open(out, "x"), indent=2)

np.savez_compressed(
    "reports/challenge_candidate_scores.npz",
    point_score=point_score,
    flags=flags,
    labels=labels,
)

base = json.load(open("challenge/baseline/ae_eval.json"))

passed = (
    result["events_detected"] >= base["events_detected"]
    and result["false_alarm_episodes"] <= base["false_alarm_episodes"]
)

comparison = {
    "baseline": base,
    "candidate": result,
    "acceptance_passed": passed,
}

json.dump(
    comparison,
    open("reports/challenge_comparison.json", "w"),
    indent=2,
)

print(f"{'Metric':<26}{'v1.0':>12}{'v1.1':>12}")

for key in [
    "precision", "recall", "f1",
    "events_detected", "false_alarm_episodes",
]:
    print(
        f"{key:<26}"
        f"{base[key]:>12.4f}"
        f"{result[key]:>12.4f}"
    )

print("\n========== INCIDENT RESULTS ==========")

for e in events:
    print(
        e["type"],
        "detected=", e["detected"],
        "delay=", e["delay_min"],
        "score=", round(e["max_score"], 4),
    )

with open("reports/challenge.md", "w") as f:
    f.write(
        "# Challenge Extension: Version 1.1\n\n"
        "Author: Tariq Hussain\n\n"
        "## Selection methodology\n\n"
        "Twelve Optuna trials, capped at eight epochs, "
        "used synthetic validation incidents only. "
        "Trial 9 was the first highest-scoring trial. "
        "The winner was frozen before final retraining "
        "and candidate test evaluation.\n\n"
        "## Real-test comparison\n\n"
        "| Metric | v1.0 | v1.1 |\n"
        "|---|---:|---:|\n"
    )

    for key in [
        "precision", "recall", "f1",
        "events_detected", "false_alarm_episodes",
    ]:
        f.write(
            f"| {key} | {base[key]:.4f} | "
            f"{result[key]:.4f} |\n"
        )

    f.write(
        "\nTechnical acceptance: "
        + ("PASS" if passed else "FAIL")
        + "\n\n"
        "The main lab previously evaluated the real test split. "
        "Challenge hyperparameter selection did not use those "
        "results. The frozen candidate received one offline "
        "test evaluation before the required API canary checks.\n"
    )

print("\nCandidate acceptance:", "PASS" if passed else "FAIL")
print("PASS: Final evaluation evidence preserved")

if not passed:
    raise SystemExit(
        "STOP: Candidate did not meet acceptance criteria. "
        "Do not retune using test results."
    )
