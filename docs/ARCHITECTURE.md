# System Architecture

Author: Tariq Hussain
Lab: 74_Deep_Learning_II

## Data pipeline

- 20,160 telemetry records.
- 3,000 application log sessions.
- Chronological telemetry partitioning.
- Training-only scaler fitting.
- Temporal sequence windows.

## Models

- LSTM and GRU forecasting.
- LSTM autoencoder anomaly detection.
- DeepLog next-event prediction.
- Transformer attention classification.
- Optuna hyperparameter optimisation.

## Serving

- ONNX opset 17.
- ONNX Runtime CPU inference.
- FastAPI REST API.
- Non-root Docker containers.
- Baseline v1.0 and experimental canary v1.1.

![Architecture](../portfolio/01_system_architecture.png)

![Deployment](../portfolio/05_deployment_topology.png)
