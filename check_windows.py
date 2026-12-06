#!/usr/bin/env python3
import numpy as np
import pandas as pd

from common import (
    FEATURES, WINDOW, Scaler,
    load_splits, load_sessions, make_windows,
)

train, val, test = load_splits()

print(
    f"splits      : train={len(train)} val={len(val)} "
    f"test={len(test)} (test starts at row {test.index[0]})"
)

anomaly_counts = [
    int(d.is_anomaly.sum()) for d in (train, val, test)
]

print("anomalous points per split:", *anomaly_counts)

assert [len(train), len(val), len(test)] == [14112, 2016, 4032]
assert anomaly_counts == [0, 0, 200]
assert train.timestamp.max() < val.timestamp.min()
assert val.timestamp.max() < test.timestamp.min()

scaler = Scaler().fit(train[FEATURES].to_numpy())
tgt = FEATURES.index("latency_ms")

sc = {
    k: scaler.transform(d[FEATURES].to_numpy())
    for k, d in {
        "train": train,
        "val": val,
        "test": test,
    }.items()
}

Xtr, ytr = make_windows(sc["train"], WINDOW, 5, tgt)
Xva, yva = make_windows(sc["val"], WINDOW, 5, tgt)
Xte, yte = make_windows(sc["test"], WINDOW, 5, tgt)

print(
    f"forecast X/y: train {Xtr.shape} {ytr.shape} "
    f"| val {Xva.shape} | test {Xte.shape}"
)

A = [
    make_windows(sc[k], WINDOW).shape
    for k in ("train", "val", "test")
]

print(f"autoenc X   : train {A[0]} | val {A[1]} | test {A[2]}")

assert Xtr.shape == (14048, 60, 4)
assert ytr.shape == (14048, 5)
assert Xva.shape == (1952, 60, 4)
assert Xte.shape == (3968, 60, 4)

assert A == [
    (14053, 60, 4),
    (1957, 60, 4),
    (3973, 60, 4),
]

assert Xtr.dtype == np.float32
assert ytr.dtype == np.float32
assert Xtr.flags.writeable
assert ytr.flags.writeable

assert not np.shares_memory(Xtr, sc["train"])
assert not np.shares_memory(ytr, sc["train"])

assert np.allclose(Xtr[0], sc["train"][:WINDOW])
assert np.allclose(ytr[0], sc["train"][WINDOW:WINDOW + 5, tgt])
assert np.allclose(Xtr[1, -1], sc["train"][WINDOW])

print("window/target alignment: OK")

full = Scaler().fit(
    pd.concat([train, val, test])[FEATURES].to_numpy()
)

print("scaler mean (train only):", np.round(scaler.mean_, 3))
print("scaler mean (ALL data)  :", np.round(full.mean_, 3))

assert np.allclose(sc["train"].mean(axis=0), 0, atol=1e-6)
assert np.allclose(sc["train"].std(axis=0), 1, atol=1e-6)
assert not np.allclose(scaler.mean_, full.mean_)

print("PASS: Training-only scaling")
print("PASS: Chronological split isolation")
print("PASS: No test-data leakage")
print("PASS: Writable float32 window copies")

a = np.arange(20, dtype=float).reshape(10, 2)
X, y = make_windows(a, 3, 2, 1)
Xa = make_windows(a, 3)

assert X.shape == (6, 3, 2)
assert y.shape == (6, 2)
assert Xa.shape == (8, 3, 2)
assert y[0].tolist() == [7.0, 9.0]
assert X[0, :, 1].tolist() == [1.0, 3.0, 5.0]

print("PASS: Original synthetic window test")
print(X.shape, y.shape, Xa.shape, X.dtype,
      y[0].tolist(), X[0, :, 1].tolist())

tr, va, te = load_sessions()

assert [len(tr), len(va), len(te)] == [1800, 600, 600]

assert not set(tr.session_id) & set(va.session_id)
assert not set(tr.session_id) & set(te.session_id)
assert not set(va.session_id) & set(te.session_id)

print("PASS: Session splits: 1800 / 600 / 600")
print("PASS: No overlapping session IDs")
print("Task 2 OK")
