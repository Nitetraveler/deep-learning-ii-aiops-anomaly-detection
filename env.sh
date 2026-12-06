#!/usr/bin/env bash

cd "$HOME/dl2-lab" || return 1

source .venv/bin/activate

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
