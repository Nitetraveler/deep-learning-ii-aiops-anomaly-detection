#!/usr/bin/env python3
"""Self-supervised autoencoder hyperparameter selection."""
import json

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from common import (
    FEATURES, WINDOW, Scaler,
    fit, make_windows, predict, set_seed,
)

from train_lstm_ae import (
    LSTMAutoencoder, window_scores, flag_runs,
)

set_seed(42)

# Deliberately exclude all real test rows.
df = pd.read_csv("data/metrics.csv", nrows=16128)

train = df.iloc[:14112]
val = df.iloc[14112:16128]

injected = pd.read_csv("data/val_injected.csv")

events = json.load(
    open("data/val_injected_events.json")
)

assert len(train) == 14112
assert len(val) == 2016
assert train.is_anomaly.sum() == 0
assert val.is_anomaly.sum() == 0

scaler = Scaler().fit(train[FEATURES].to_numpy())

def prep(d):
    return make_windows(
        scaler.transform(d[FEATURES].to_numpy()),
        WINDOW,
    )

Xtr = prep(train)
Xva = prep(val)
Xinj = prep(injected)

labels = injected.is_anomaly.to_numpy()

def loaders():
    return (
        DataLoader(
            TensorDataset(
                torch.from_numpy(Xtr),
                torch.from_numpy(Xtr),
            ),
            batch_size=256,
            shuffle=True,
        ),
        DataLoader(
            TensorDataset(
                torch.from_numpy(Xva),
                torch.from_numpy(Xva),
            ),
            batch_size=1024,
        ),
    )

def objective(trial):
    set_seed(42)

    hidden = trial.suggest_categorical(
        "hidden", [16, 32, 64]
    )

    latent = trial.suggest_categorical(
        "latent", [8, 16, 32]
    )

    lr = trial.suggest_float(
        "lr", 5e-4, 5e-3, log=True
    )

    last_k = trial.suggest_categorical(
        "last_k", [1, 3, 5, 10]
    )

    q = trial.suggest_categorical(
        "q", [99.0, 99.5, 99.9]
    )

    model = LSTMAutoencoder(
        hidden=hidden,
        latent=latent,
    )

    tr_dl, va_dl = loaders()

    fit(
        model,
        tr_dl,
        va_dl,
        nn.MSELoss(),
        epochs=8,
        lr=lr,
        patience=3,
        clip=1.0,
    )

    vs = window_scores(
        Xva, predict(model, Xva), last_k
    )

    threshold = float(np.percentile(vs, q))

    scores = window_scores(
        Xinj, predict(model, Xinj), last_k
    )

    flags = np.zeros(len(injected), dtype=bool)
    flags[WINDOW-1:] = scores > threshold

    detected = sum(
        bool(flags[
            e["start"]:e["start"] + e["duration"]
        ].any())
        for e in events
    )

    false_alarms = sum(
        1 for s, e in flag_runs(flags)
        if labels[s:e].sum() == 0
    )

    missed = len(events) - detected

    denom = 2 * detected + false_alarms + missed

    f1 = 2 * detected / denom if denom else 0.0

    value = f1 - 0.05 * false_alarms

    trial.set_user_attr("events_detected", detected)
    trial.set_user_attr("false_alarm_episodes", false_alarms)
    trial.set_user_attr("incident_f1", f1)
    trial.set_user_attr("threshold", threshold)
    trial.set_user_attr("epochs_cap", 8)

    print(
        f"TRIAL {trial.number}: detected={detected}/6 "
        f"false_alarms={false_alarms} "
        f"incident_f1={f1:.4f} objective={value:.4f}",
        flush=True,
    )

    return value


study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
)

# Include the prescribed baseline as a reference candidate.
study.enqueue_trial({
    "hidden": 32,
    "latent": 16,
    "lr": 0.002,
    "last_k": 5,
    "q": 99.5,
})

study.optimize(
    objective,
    n_trials=12,
    n_jobs=1,
)

study.trials_dataframe().to_csv(
    "reports/optuna_trials.csv",
    index=False,
)

best = study.best_trial

result = {
    "trials": len(study.trials),
    "best_trial": best.number,
    "objective": best.value,
    "params": best.params,
    "validation_metrics": best.user_attrs,
    "selection_data": "synthetic validation incidents only",
}

with open("reports/optuna_best.json", "w") as f:
    json.dump(result, f, indent=2)

print("\n========== WINNING CONFIGURATION ==========")
print(json.dumps(result, indent=2))
print("PASS: 12 trials completed")
print("PASS: No real test data used for tuning")
