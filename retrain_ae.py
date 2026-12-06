#!/usr/bin/env python3
"""Retrain the frozen Optuna winner without accessing test rows."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import (
    FEATURES, WINDOW, Scaler,
    fit, make_windows, predict, set_seed,
)
from train_lstm_ae import LSTMAutoencoder, window_scores

set_seed(42)

out = Path("challenge/candidate")

selection = json.load(open("reports/optuna_best.json"))
p = selection["params"]

df = pd.read_csv("data/metrics.csv", nrows=16128)

train = df.iloc[:14112]
val = df.iloc[14112:16128]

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

Xtr, Xva = prep(train), prep(val)

model = LSTMAutoencoder(
    hidden=p["hidden"],
    latent=p["latent"],
)

history = fit(
    model,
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
    nn.MSELoss(),
    epochs=20,
    lr=p["lr"],
    patience=4,
    clip=1.0,
)

scores = window_scores(
    Xva, predict(model, Xva), p["last_k"]
)

threshold = float(np.percentile(scores, p["q"]))

config = {
    "version": "1.1",
    "window": WINDOW,
    "features": FEATURES,
    "hidden": p["hidden"],
    "latent": p["latent"],
    "lr": p["lr"],
    "last_k": p["last_k"],
    "q": p["q"],
    "threshold": threshold,
    "selected_trial": selection["best_trial"],
    "parameters": sum(x.numel() for x in model.parameters()),
}

torch.save(model.state_dict(), out / "lstm_ae.pt")

scaler.save(str(out / "scaler.json"))

json.dump(config, open(out / "ae_config.json", "w"), indent=2)

json.dump(
    history,
    open("reports/challenge_training_history.json", "w"),
    indent=2,
)

np.save(out / "validation_scores.npy", scores)

print(json.dumps(config, indent=2))
print("PASS: Winning configuration retrained")
print("PASS: Threshold calibrated on normal validation")
print("PASS: No real test rows accessed")
