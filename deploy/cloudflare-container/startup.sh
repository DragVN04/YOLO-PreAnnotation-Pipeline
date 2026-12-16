#!/bin/sh
set -eu

mkdir -p /app/data/raw /app/outputs

export DASHBOARD_DEVICE=cpu
export DASHBOARD_RUNS_DIR="\${DASHBOARD_RUNS_DIR:-/app/outputs/dashboard}"
export PYTHONPATH=/app

exec uvicorn scripts.dashboard:app --host 0.0.0.0 --port 8000 --workers 1
