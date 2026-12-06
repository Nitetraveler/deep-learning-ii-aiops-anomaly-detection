#!/usr/bin/env python3
"""Train LSTM/GRU latency forecasters and benchmark against persistence."""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, TensorDataset

from common import (
    FEATURES, WINDOW, Scaler, fit,
    load_splits, make_windows, predict, set_seed,
)

HORIZON = 5
TARGET = FEATURES.index("latency_ms")


class LSTMForecaster(nn.Module):
    def __init__(self, n_features=4, hidden=64, layers=2,
                 horizon=HORIZON, dropout=0.2):
        super().__init__()
        self.rnn = nn.LSTM(
            n_features, hidden, num_layers=layers,
            batch_first=True, dropout=dropout,
        )
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


class GRUForecaster(nn.Module):
    def __init__(self, n_features=4, hidden=64, layers=2,
                 horizon=HORIZON, dropout=0.2):
        super().__init__()
        self.rnn = nn.GRU(
            n_features, hidden, num_layers=layers,
            batch_first=True, dropout=dropout,
        )
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


MODELS = {"lstm": LSTMForecaster, "gru": GRUForecaster}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lstm,gru")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--no-scale", action="store_true")
    ap.add_argument("--out", default="reports/forecast.json")
    args = ap.parse_args()

    set_seed(42)

    train, val, test = load_splits()
    scaler = Scaler().fit(train[FEATURES].to_numpy())

    if args.no_scale:
        scaler.mean_ = np.zeros(len(FEATURES))
        scaler.std_ = np.ones(len(FEATURES))

    def prep(df):
        return make_windows(
            scaler.transform(df[FEATURES].to_numpy()),
            WINDOW, HORIZON, TARGET,
        )

    Xtr, ytr = prep(train)
    Xva, yva = prep(val)
    Xte, yte = prep(test)

    tr_dl = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
        batch_size=256, shuffle=True,
    )

    va_dl = DataLoader(
        TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
        batch_size=1024,
    )

    clean = sliding_window_view(
        test["is_anomaly"].to_numpy(), WINDOW + HORIZON
    ).max(axis=1) == 0

    mu, sd = scaler.mean_[TARGET], scaler.std_[TARGET]

    def to_ms(z):
        return z * sd + mu

    y_ms = to_ms(yte[clean])

    persistence = np.repeat(
        Xte[clean][:, -1, TARGET][:, None],
        HORIZON, axis=1,
    )

    p_err = np.abs(to_ms(persistence) - y_ms)

    results = {
        "persistence": {
            "mae_ms": float(p_err.mean()),
            "mae_per_step_ms": p_err.mean(0).round(3).tolist(),
            "params": 0,
        }
    }

    print(f"clean test windows: {clean.sum()} of {len(clean)}")

    for name in args.models.split(","):
        set_seed(42)
        model = MODELS[name]()
        n_params = sum(p.numel() for p in model.parameters())

        print(f"\n== training {name} ({n_params} parameters) ==")

        t0 = time.time()

        history = fit(
            model, tr_dl, va_dl, nn.MSELoss(),
            epochs=args.epochs, lr=args.lr,
            patience=4, clip=args.clip, weight_decay=1e-5,
        )

        err = np.abs(to_ms(predict(model, Xte[clean])) - y_ms)

        results[name] = {
            "mae_ms": float(err.mean()),
            "mae_per_step_ms": err.mean(0).round(3).tolist(),
            "params": n_params,
            "train_seconds": round(time.time() - t0, 1),
        }

        suffix = "_noscale" if args.no_scale else ""

        with open(f"reports/{name}{suffix}_history.json", "w") as f:
            json.dump(history, f, indent=2)

        if not args.no_scale:
            torch.save(
                model.state_dict(),
                f"models/{name}_forecaster.pt",
            )

    print(f"\n{'model':<12}{'params':>8}{'MAE ms':>9}  per-step MAE")

    for k, v in results.items():
        print(
            f"{k:<12}{v['params']:>8}"
            f"{v['mae_ms']:>9.2f}  {v['mae_per_step_ms']}"
        )

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
