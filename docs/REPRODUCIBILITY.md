# Reproducibility Guide

Author: Tariq Hussain

## Environment

Ubuntu 24.04 LTS
Python 3.12
PyTorch 2.3.1 CPU
Docker

See constraints.txt and requirements-lock.txt.

## Main experiments

Documentation only: reproduce in a separate workspace.

    python gen_data.py
    python parse_logs.py
    python check_windows.py
    python train_forecast.py
    python train_lstm_ae.py
    python deeplog.py
    python transformer_cls.py
    python export_onnx.py

## Challenge experiments

    python inject.py
    python tune_ae.py
    python retrain_ae.py
    python evaluate_candidate.py
    python export_candidate.py

The recorded candidate failed one acceptance criterion.
Preserve its original evaluation evidence.

Some scripts were adapted during fast-track execution.
Candidate retraining used a 20-epoch budget.
Threshold sensitivity reused the frozen baseline model.

## Portfolio

    python tools/generate_portfolio.py

## Integrity

Verify the SHA-256 manifests in evidence/.

Results are based on synthetic laboratory data.
Numerical reproduction may vary across platforms.
