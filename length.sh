#!/usr/bin/env bash
set -eu
r=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$r" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$r/.venv/bin/python" -P -m note_length_v1.cli "$@"
