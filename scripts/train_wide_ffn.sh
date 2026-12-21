#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
PYTHON="${PYTHON:-.venv/bin/python}"
exec "$PYTHON" -u train.py --config configs/wide_ffn.yaml "$@"
