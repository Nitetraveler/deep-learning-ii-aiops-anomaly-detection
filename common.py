"""Shared helpers for the Deep Learning II lab."""
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view

FEATURES = ["cpu_pct", "mem_pct", "latency_ms", "error_rate"]
WINDOW = 60
PAD, EOS, VOCAB = 0, 13, 14

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)

def load_splits(path="data/metrics.csv"):
    """Chronological 70/10/20 split."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    n = len(df)
    a, b = n * 70 // 100, n * 80 // 100
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()

def load_sessions(path="data/events.csv"):
    """Session split 60/20/20 by session ID."""
    df = pd.read_csv(path).sort_values("session_id").reset_index(drop=True)
    df["seq"] = df["events"].apply(
        lambda s: [int(e) for e in str(s).split()]
    )
    n = len(df)
    a, b = n * 60 // 100, n * 80 // 100
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()

class Scaler:
    """Per-feature standardisation."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def inverse(self, X):
        return X * self.std_ + self.mean_

    def save(self, path):
        with open(path, "w") as f:
            json.dump({
                "features": FEATURES,
                "mean": self.mean_.tolist(),
                "std": self.std_.tolist(),
            }, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        s = cls()
        s.mean_ = np.array(d["mean"])
        s.std_ = np.array(d["std"])
        return s

def make_windows(arr, window, horizon=0, target_col=None):
    """Return writable float32 forecasting or reconstruction windows."""
    n_win = len(arr) - window - horizon + 1

    X = sliding_window_view(
        arr, window, axis=0
    )[:n_win].transpose(0, 2, 1).astype(np.float32)

    if horizon == 0:
        return X

    y = sliding_window_view(
        arr[window:, target_col], horizon
    )[:n_win].astype(np.float32)

    return X, y

@torch.no_grad()
def evaluate_loss(model, loader, loss_fn):
    model.eval()
    total, n = 0.0, 0

    for xb, yb in loader:
        total += loss_fn(model(xb), yb).item() * len(xb)
        n += len(xb)

    return total / n

def fit(model, train_dl, val_dl, loss_fn, epochs=20, lr=1e-3,
        patience=4, clip=1.0, weight_decay=0.0):
    """Adam, scheduling, clipping and early stopping."""

    opt = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=1
    )

    best, best_state, bad, history = float("inf"), None, 0, []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr, n, max_gn = 0.0, 0, 0.0

        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()

            if clip and clip > 0:
                gn = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), clip
                )
                max_gn = max(max_gn, float(gn))

            opt.step()
            tr += loss.item() * len(xb)
            n += len(xb)

        va = evaluate_loss(model, val_dl, loss_fn)
        sched.step(va)

        history.append({
            "epoch": ep,
            "train": tr / n,
            "val": va,
        })

        print(
            f"epoch {ep:02d} train={tr / n:.4f} val={va:.4f} "
            f"lr={opt.param_groups[0]['lr']:.1e} "
            f"max_grad_norm={max_gn:.2f} "
            f"time={time.time() - t0:.1f}s"
        )

        if va < best - 1e-5:
            best = va
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1

            if bad >= patience:
                print(f"early stopping at epoch {ep} (best val={best:.4f})")
                break

    model.load_state_dict(best_state)
    return history

@torch.no_grad()
def predict(model, X, batch_size=1024):
    model.eval()

    outs = [
        model(torch.from_numpy(X[i:i + batch_size])).numpy()
        for i in range(0, len(X), batch_size)
    ]

    return np.concatenate(outs)
