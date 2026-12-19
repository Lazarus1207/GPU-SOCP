#!/usr/bin/env bash
# Server smoke test: native PDHCG on square16 for all three formulations.
# Usage: CUDA_VISIBLE_DEVICES=4 GPU=4 bash run_smoke.sh [bundle_dir]
set -euo pipefail

BUNDLE_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BUNDLE_DIR="$(cd "$BUNDLE_DIR" && pwd)"
PY="${PY:-${BUNDLE_DIR}/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY="python3"; fi
export PYTHONPATH="${BUNDLE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${BUNDLE_DIR}/results" "${BUNDLE_DIR}/logs"

cd "${BUNDLE_DIR}"
exec "$PY" src/run_native_benchmark.py \
  --models pure_soc,pauli_p1,l1swap \
  --instances square16 \
  --eps "${EPS:-1e-4}" \
  --device "${PDHCG_DEVICE:-cuda}" \
  --time-limit "${TIME_LIMIT:-600}" \
  --iteration-limit "${ITERATION_LIMIT:-0}" \
  --outdir "${BUNDLE_DIR}/results" \
  --tag "${TAG:-smoke}"
