#!/usr/bin/env python3
"""Evidence-driven engineering portfolio — Tariq Hussain."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.ticker import MaxNLocator

OUT = Path("portfolio")
OUT.mkdir(exist_ok=True)

AUTHOR = "Tariq Hussain"
PROJECT = "Deep Learning II | AIOps Anomaly Detection"

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#162238",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#f8fafc",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#334155",
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

CYAN = "#38bdf8"
GREEN = "#34d399"
AMBER = "#fbbf24"
RED = "#fb7185"
PURPLE = "#a78bfa"

COLORS = [CYAN, GREEN, AMBER, PURPLE, RED]

created = []

def jl(path):
    return json.load(open(path))

def figure(title, subtitle=""):
    fig, ax = plt.subplots(figsize=(13, 7.3))

    fig.subplots_adjust(
        left=.10, right=.95,
        top=.82, bottom=.18
    )

    fig.text(
        .06, .94, title,
        fontsize=23, weight="bold"
    )

    fig.text(
        .06, .89, subtitle,
        fontsize=11, color="#94a3b8"
    )

    fig.text(
        .06, .045,
        f"{AUTHOR} | {PROJECT}",
        fontsize=10, color="#94a3b8"
    )

    fig.text(
        .95, .045, "DEC 2026",
        ha="right", color=CYAN,
        fontsize=10, weight="bold"
    )

    return fig, ax

def save(fig, name):
    path = OUT / f"{len(created)+1:02d}_{name}.png"

    fig.savefig(path, dpi=180)
    plt.close(fig)

    created.append(str(path))
    print("PASS:", path)

def bars(name, title, labels, values,
         ylabel="", subtitle="", colors=None):

    fig, ax = figure(title, subtitle)

    b = ax.bar(
        labels, values,
        color=colors or [
            COLORS[i % len(COLORS)]
            for i in range(len(values))
        ],
        width=.62
    )

    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.35)
    ax.set_axisbelow(True)

    ax.bar_label(
        b,
        labels=[
            f"{v:,.4g}" for v in values
        ],
        padding=5,
        fontsize=11
    )

    ax.margins(y=.18)

    save(fig, name)

def flow(name, title, nodes, subtitle=""):
    fig, ax = figure(title, subtitle)
    ax.axis("off")

    y = np.linspace(.92, .08, len(nodes))

    for i, (yy, node) in enumerate(zip(y, nodes)):
        ax.text(
            .5, yy, node,
            ha="center", va="center",
            fontsize=13,
            bbox=dict(
                boxstyle="round,pad=.65",
                facecolor="#1e293b",
                edgecolor=COLORS[i % len(COLORS)],
                linewidth=1.8
            ),
            transform=ax.transAxes
        )

        if i < len(nodes)-1:
            ax.annotate(
                "",
                xy=(.5, y[i+1]+.045),
                xytext=(.5, yy-.045),
                xycoords=ax.transAxes,
                arrowprops=dict(
                    arrowstyle="->",
                    color="#94a3b8",
                    lw=1.7
                )
            )

    save(fig, name)

def comparison(name, title, labels, a, b,
               ylabel="", subtitle=""):

    fig, ax = figure(title, subtitle)

    x = np.arange(len(labels))

    p = ax.bar(
        x-.19, a, .38,
        color=CYAN, label="v1.0"
    )

    q = ax.bar(
        x+.19, b, .38,
        color=GREEN, label="v1.1"
    )

    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.legend(
        facecolor="#1e293b",
        labelcolor="white"
    )

    ax.bar_label(p, fmt="%.3g", padding=4)
    ax.bar_label(q, fmt="%.3g", padding=4)

    ax.grid(axis="y", alpha=.3)
    ax.set_axisbelow(True)
    ax.margins(y=.18)

    save(fig, name)

metrics = pd.read_csv("data/metrics.csv")
events = jl("data/anomalies.json")
forecast = jl("reports/forecast.json")
ae = jl("reports/ae_eval.json")
deep = jl("reports/deeplog.json")
transformer = jl("reports/transformer.json")
parity = jl("reports/onnx_parity.json")
latency = jl("reports/api_latency.json")
optuna = jl("reports/optuna_best.json")
challenge = jl("reports/challenge_comparison.json")
canary = jl("reports/canary_summary.json")
candidate = jl("challenge/candidate/ae_config.json")

base = challenge["baseline"]
cand = challenge["candidate"]

# 01 — System architecture
flow(
    "system_architecture",
    "End-to-end AIOps architecture",
    [
        "Synthetic telemetry and application logs",
        "Leakage-safe preprocessing and sequence windows",
        "LSTM / GRU / Autoencoder / DeepLog / Transformer",
        "Validation calibration and ONNX export",
        "FastAPI scoring services and canary comparison",
    ],
    "Implemented engineering pipeline"
)

# 02 — Chronological split
bars(
    "chronological_split",
    "Chronological telemetry partition",
    ["Training", "Validation", "Test"],
    [14112, 2016, 4032],
    "Rows",
    "70 / 10 / 20 split — no random temporal mixing"
)

# 03 — Preprocessing
flow(
    "preprocessing_pipeline",
    "Leakage-safe preprocessing",
    [
        "20,160 chronological telemetry records",
        "Fit scaler on training partition only",
        "Transform validation and test partitions",
        "Construct 60-step sequence windows",
        "Train models and evaluate held-out sequences",
    ]
)

# 04 — Model architecture overview
flow(
    "model_architecture",
    "Sequence-model engineering",
    [
        "Input: 60-step multivariate telemetry",
        "LSTM / GRU: next-five-step latency forecasting",
        "LSTM autoencoder: sequence reconstruction",
        "DeepLog / Transformer: event-sequence analysis",
        "Thresholded anomaly decisions and explanations",
    ]
)

# 05 — Deployment topology
flow(
    "deployment_topology",
    "Dual-version deployment topology",
    [
        "PyTorch trained model checkpoints",
        "ONNX Runtime — CPU inference",
        "Non-root Docker containers — UID 10001",
        "Baseline v1.0 :8080 | Canary v1.1 :8081",
        "26 identical payloads per deployment",
    ]
)

# 06–09 — Actual telemetry features
for feature, title in [
    ("cpu_pct", "CPU utilisation"),
    ("mem_pct", "Memory utilisation"),
    ("latency_ms", "Application latency"),
    ("error_rate", "Application error rate"),
]:
    fig, ax = figure(
        title,
        "Measured synthetic telemetry with incident intervals"
    )

    ax.plot(
        metrics[feature].to_numpy(),
        color=CYAN, lw=.55
    )

    for e in events:
        ax.axvspan(
            e["start"],
            e["start"]+e["duration"],
            color=RED, alpha=.3
        )

    ax.axvline(14112, color=AMBER, ls="--")
    ax.axvline(16128, color=GREEN, ls="--")

    ax.set_xlabel("Chronological minute")
    ax.set_ylabel(feature)
    ax.grid(alpha=.2)

    save(fig, f"telemetry_{feature}")

# 10 — Incident duration
bars(
    "incident_durations",
    "Six injected telemetry incidents",
    [e["type"].replace("_", "\n") for e in events],
    [e["duration"] for e in events],
    "Duration (minutes)",
    "Total labelled anomalous points: 200"
)

# 11 — Forecast MAE
bars(
    "forecast_mae",
    "Latency forecasting accuracy",
    ["Persistence", "LSTM", "GRU"],
    [
        forecast[k]["mae_ms"]
        for k in ["persistence", "lstm", "gru"]
    ],
    "MAE (ms)",
    "Clean held-out forecast windows — lower is better"
)

# 12 — Forecast improvement
p = forecast["persistence"]["mae_ms"]

bars(
    "forecast_improvement",
    "Improvement over persistence",
    ["LSTM", "GRU"],
    [
        100*(1-forecast[k]["mae_ms"]/p)
        for k in ["lstm", "gru"]
    ],
    "MAE reduction (%)"
)

# 13 — Forecast parameters
bars(
    "forecast_parameters",
    "Recurrent model parameter efficiency",
    ["LSTM", "GRU"],
    [
        forecast["lstm"]["params"],
        forecast["gru"]["params"]
    ],
    "Trainable parameters"
)

# 14 — Scaling experiment
unscaled = jl("reports/forecast_noscale.json")

bars(
    "scaling_experiment",
    "Scaled versus unscaled forecasting",
    ["Scaled LSTM", "Unscaled LSTM"],
    [
        forecast["lstm"]["mae_ms"],
        unscaled["lstm"]["mae_ms"]
    ],
    "Test MAE (ms)",
    "Scaled: 15 epochs | Unscaled experiment: 3 epochs"
)

# 15 — Autoencoder reconstruction scores
d = np.load("reports/ae_scores.npz")

fig, ax = figure(
    "Autoencoder anomaly scores",
    "Baseline reconstruction error on real test partition"
)

x = np.arange(len(d["point_score"])) + 16128

ax.plot(
    x, d["point_score"],
    color=CYAN, lw=1
)

ax.axhline(
    ae["threshold"],
    color=AMBER, ls="--",
    label="Validation-calibrated threshold"
)

for e in events:
    ax.axvspan(
        e["start"],
        e["start"]+e["duration"],
        color=RED, alpha=.2
    )

ax.set_yscale("symlog", linthresh=.1)
ax.set_xlabel("Chronological minute")
ax.set_ylabel("Reconstruction MSE")
ax.legend(facecolor="#1e293b", labelcolor="white")

save(fig, "autoencoder_scores")

# 16 — Validation threshold
fig, ax = figure(
    "Normal validation score distribution",
    "Baseline threshold calibrated at percentile 99.5"
)

ax.hist(
    d["val_scores"],
    bins=50, color=CYAN, alpha=.85
)

ax.axvline(
    ae["threshold"],
    color=AMBER, lw=2,
    label=f'Threshold {ae["threshold"]:.6f}'
)

ax.legend(facecolor="#1e293b", labelcolor="white")
ax.set_xlabel("Reconstruction MSE")
ax.set_ylabel("Windows")

save(fig, "validation_threshold")

# 17 — Baseline classification
bars(
    "autoencoder_metrics",
    "Baseline anomaly classification",
    ["Precision", "Recall", "F1"],
    [100*ae[k] for k in ["precision", "recall", "f1"]],
    "Percentage",
    "Point-wise held-out test metrics"
)

# 18 — Incident detection delays
bars(
    "incident_detection_delays",
    "Baseline incident detection latency",
    [
        e["type"].replace("_", "\n")
        for e in ae["per_event"]
    ],
    [
        e["delay_min"]
        for e in ae["per_event"]
    ],
    "Minutes",
    "All six real incidents detected"
)

# 19 — Log classification
comparison(
    "log_model_metrics",
    "DeepLog versus Transformer",
    ["Precision", "Recall", "F1"],
    [100*deep[k] for k in ["precision", "recall", "f1"]],
    [
        100*transformer[k]
        for k in ["precision", "recall", "f1"]
    ],
    "Percentage",
    "Cyan: DeepLog | Green: Transformer"
)

# 20 — DeepLog confusion matrix
for number, name in [
    (20, "deeplog"),
    (21, "transformer"),
]:
    pred = pd.read_csv(
        f"reports/{name}_predictions.csv"
    )

    y = pred["label"].astype(int)
    p = pred["pred"].astype(int)

    cm = np.array([
        [((y==i)&(p==j)).sum() for j in [0,1]]
        for i in [0,1]
    ])

    fig, ax = figure(
        f"{name.title()} confusion matrix",
        "Actual held-out session predictions"
    )

    ax.imshow(cm, cmap="Blues")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i,j]),
                ha="center", va="center",
                fontsize=25, weight="bold",
                color=(
                    "white" if cm[i,j]>cm.max()/2
                    else "#0f172a"
                )
            )

    ax.set_xticks([0,1], ["Normal", "Anomaly"])
    ax.set_yticks([0,1], ["Normal", "Anomaly"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    save(fig, f"{name}_confusion_matrix")

# 22 — Attention masking
mask = jl("reports/mask_invariance.json")

bars(
    "attention_masking",
    "Transformer padding invariance",
    ["Without mask", "With mask"],
    [mask["without_mask"], mask["with_mask"]],
    "Maximum output difference",
    "Untrained model padding experiment"
)

# 23 — ONNX numerical parity
fig, ax = figure(
    "PyTorch and ONNX numerical parity",
    "Both numerical errors below the 1e-4 acceptance limit"
)

values = [
    parity["recon_max_abs_diff"],
    parity["score_max_abs_diff"],
    1e-4
]

ax.bar(
    ["Reconstruction", "Anomaly score", "Tolerance"],
    values, color=[GREEN, CYAN, AMBER]
)

ax.set_yscale("log")
ax.set_ylabel("Maximum absolute difference")

for i,v in enumerate(values):
    ax.text(i, v*1.2, f"{v:.2e}", ha="center")

ax.set_ylim(min(values)/3, 1e-3)

save(fig, "onnx_parity")

# 24 — Baseline HTTP latency
bars(
    "api_latency",
    "Baseline API latency benchmark",
    ["Mean", "P50", "P95", "P99", "Max"],
    [
        latency[k]
        for k in [
            "mean_ms", "p50_ms", "p95_ms",
            "p99_ms", "max_ms"
        ]
    ],
    "Milliseconds",
    "100 measured HTTP scoring requests"
)

# 25 — Deployment model size
bars(
    "deployment_model_size",
    "ONNX model artifact sizes",
    ["Baseline v1.0", "Canary v1.1"],
    [
        Path("models/lstm_ae.onnx").stat().st_size/1024,
        Path(
            "challenge/serve-v1.1/lstm_ae.onnx"
        ).stat().st_size/1024
    ],
    "KiB",
    "Actual serialized ONNX files"
)

# 26 — Optuna search
trials = pd.read_csv("reports/optuna_trials.csv")

values = trials["value"].to_numpy()

fig, ax = figure(
    "Optuna hyperparameter optimisation",
    "12 trials — synthetic validation incidents only"
)

ax.plot(
    trials["number"], values,
    "o-", color=CYAN, label="Trial objective"
)

ax.plot(
    trials["number"],
    np.maximum.accumulate(values),
    color=GREEN, lw=2.5,
    label="Best objective"
)

ax.axvline(
    optuna["best_trial"],
    color=AMBER, ls="--",
    label="Selected trial"
)

ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_xlabel("Trial number")
ax.set_ylabel("Penalised incident F1")
ax.legend(facecolor="#1e293b", labelcolor="white")

save(fig, "optuna_optimisation")

# 27 — Candidate quality comparison
comparison(
    "candidate_quality",
    "Baseline versus candidate classification",
    ["Precision", "Recall", "F1"],
    [100*base[k] for k in ["precision", "recall", "f1"]],
    [100*cand[k] for k in ["precision", "recall", "f1"]],
    "Percentage",
    "Frozen candidate — final real-test evaluation"
)

# 28 — Parameter reduction
bars(
    "candidate_parameter_reduction",
    "Candidate architecture compression",
    ["Baseline v1.0", "Canary v1.1"],
    [11924, candidate["parameters"]],
    "Trainable parameters",
    "72.53% parameter reduction"
)

# 29 — Canary latency
comparison(
    "canary_latency",
    "Side-by-side canary latency",
    ["Mean", "P50", "P95", "Max"],
    [
        canary["v10"][k]
        for k in ["mean_ms","p50_ms","p95_ms","max_ms"]
    ],
    [
        canary["v11"][k]
        for k in ["mean_ms","p50_ms","p95_ms","max_ms"]
    ],
    "Milliseconds",
    "26 identical requests per deployment"
)

# 30 — Final scorecard
fig, ax = figure(
    "Final engineering acceptance",
    "Main lab accepted — challenge limitation documented"
)

ax.axis("off")

rows = [
    ("Original main-lab validator", "10 / 10", GREEN),
    ("Baseline real incident detection", "6 / 6", GREEN),
    ("DeepLog and Transformer F1", "100%", GREEN),
    ("Optuna completed trials", "12 / 12", GREEN),
    ("Canary API requests", "52 / 52", GREEN),
    ("Candidate parameter reduction", "72.53%", GREEN),
    ("Candidate false-alarm episodes", "12 / 11", RED),
    ("Strict challenge acceptance", "NOT MET", AMBER),
]

for i,(label,value,color) in enumerate(rows):
    yy = .94-i*.125

    ax.text(
        .03, yy, label,
        fontsize=13, va="center",
        transform=ax.transAxes
    )

    ax.text(
        .97, yy, value,
        fontsize=14, weight="bold",
        color=color, ha="right", va="center",
        transform=ax.transAxes
    )

    ax.plot(
        [.03,.97], [yy-.06,yy-.06],
        color="#334155", lw=.8,
        transform=ax.transAxes
    )

save(fig, "final_engineering_scorecard")

assert len(created) == 30

Path("portfolio/INDEX.md").write_text(
    "# Engineering Portfolio\n\n"
    "Author: Tariq Hussain\n\n"
    "All analytical charts use saved laboratory evidence. "
    "Architecture diagrams describe the implemented system.\n\n"
    + "\n".join(
        f"{i}. [{Path(p).stem}]({Path(p).name})"
        for i,p in enumerate(created,1)
    )
    + "\n"
)

print("\nPASS: All 30 portfolio graphics generated")
