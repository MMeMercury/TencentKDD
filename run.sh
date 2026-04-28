#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"
export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"

if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="${PYTHON_BIN:-python3}"
else
    PYTHON_BIN="${PYTHON_BIN:-python}"
fi

"${PYTHON_BIN}" -u "${SCRIPT_DIR}/train.py" \
    --dataset-id TAAC2026/data_sample_1000 \
    --epochs 5 \
    --batch-size 32 \
    --save-checkpoint \
    "$@"
