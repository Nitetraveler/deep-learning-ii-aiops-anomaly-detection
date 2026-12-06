# Deployment Runbook

Author: Tariq Hussain

## Baseline reproduction

    sudo docker build -t dl2/ae-scorer:1.0 serve/
    sudo docker run -d --name ae-scorer -p 127.0.0.1:8080:8080 --memory 512m dl2/ae-scorer:1.0

## Experimental canary

    sudo docker build -t dl2/ae-scorer:1.1 challenge/serve-v1.1/
    sudo docker run -d --name ae-scorer-v11 -p 127.0.0.1:8081:8080 --memory 512m dl2/ae-scorer:1.1

## Health checks

    curl -fsS localhost:8080/health
    curl -fsS localhost:8081/health

## Validation

    python validate.py

Recorded result: 10/10.

Retain v1.0 as the baseline.
Do not promote v1.1 without independent validation.
