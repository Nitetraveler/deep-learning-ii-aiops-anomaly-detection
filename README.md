# Deep Learning II: AIOps Anomaly Detection

## Sequence Models, Autoencoders and Attention

**Author:** Tariq Hussain

**Lab ID:** 74_Deep_Learning_II

**Completion date:** 6 December 2026

**Environment:** Ubuntu 24.04 LTS

![Validator](https://img.shields.io/badge/Validator-10%2F10-brightgreen)
![Tasks](https://img.shields.io/badge/Main_Tasks-7%2F7-brightgreen)
![Portfolio](https://img.shields.io/badge/Graphics-30-blue)
![Optuna](https://img.shields.io/badge/Optuna-12%2F12-brightgreen)
![Canary](https://img.shields.io/badge/Canary-52%2F52-brightgreen)
![Challenge](https://img.shields.io/badge/Challenge-Partial-orange)

## System Architecture

![Architecture](portfolio/01_system_architecture.png)

## Project Overview

An end-to-end AIOps anomaly detection platform
implementing LSTM, GRU, LSTM autoencoders,
DeepLog, Transformer attention, Optuna tuning,
ONNX Runtime and containerised FastAPI deployment.

## Verified Results

| Component | Result |
|---|---:|
| Main tasks | 7/7 |
| Original validator | 10/10 |
| Telemetry records | 20,160 |
| Parsed log sessions | 3,000 |
| Log parsing accuracy | 100% |
| LSTM forecast improvement | 28.88% |
| GRU forecast improvement | 29.20% |
| Baseline incident detection | 6/6 |
| DeepLog F1 | 100% |
| Transformer F1 | 100% |
| ONNX reconstruction difference | 5.96e-7 |
| Optuna trials | 12/12 |
| Canary API requests | 52/52 |
| Portfolio graphics | 30 |

## Forecasting

![Forecasting](portfolio/11_forecast_mae.png)

## Autoencoder Anomaly Detection

![Anomaly Scores](portfolio/15_autoencoder_scores.png)

## Challenge Results

| Metric | Baseline v1.0 | Candidate v1.1 |
|---|---:|---:|
| Parameters | 11924 | 3276 |
| Precision | 0.5888 | 0.6596 |
| Recall | 0.8950 | 0.9400 |
| F1 | 0.7103 | 0.7753 |
| Incidents detected | 6/6 | 6/6 |
| False-alarm episodes | 11 | 12 |

The candidate reduced model parameters by 72.53%.
Both deployment versions passed all canary requests.

Strict challenge acceptance was not met because
the candidate produced one additional false-alarm
episode. The baseline remains the approved version.

No post-test retraining or threshold manipulation
was performed.

![Candidate](portfolio/27_candidate_quality.png)

## Deployment

![Deployment](portfolio/05_deployment_topology.png)

Baseline v1.0: port 8080.
Experimental canary v1.1: localhost port 8081.

Both containers run as non-root UID 10001.

## Repository Contents

- data: Synthetic telemetry and log datasets.
- models: Trained PyTorch and ONNX models.
- reports: Evaluation and benchmark results.
- serve: Baseline FastAPI deployment.
- challenge: Optuna tuning and canary deployment.
- evidence: Execution logs and SHA-256 checksums.
- portfolio: 30 professional engineering graphics.
- docs: Technical documentation.
- tools: Portfolio generation utilities.

## Engineering Integrity

Fast-track implementations were validated against
all ten main-lab acceptance checks.

Results are based on synthetic laboratory datasets
and do not guarantee production generalisation.

## Portfolio

[View all 30 engineering graphics](portfolio/INDEX.md)

![Final Scorecard](portfolio/30_final_engineering_scorecard.png)

## Author

**Tariq Hussain**

AIOps | DevOps | Machine Learning | Deep Learning
| MLOps | Cloud Security
