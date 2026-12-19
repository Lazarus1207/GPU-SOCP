#!/usr/bin/env bash
# Full native-PDHCG timing sweep: pure SOCP, Pauli level-1, Level-1 SWAP.
# All instances are generated procedurally on the server; no CBF files needed.
# Usage: CUDA_VISIBLE_DEVICES=4 GPU=4 nohup bash run_full.sh > logs/full_gpu4.log 2>&1 &
set -euo pipefail

BUNDLE_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BUNDLE_DIR="$(cd "$BUNDLE_DIR" && pwd)"
PY="${PY:-${BUNDLE_DIR}/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY="python3"; fi
export PYTHONPATH="${BUNDLE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${BUNDLE_DIR}/results" "${BUNDLE_DIR}/logs"

cd "${BUNDLE_DIR}"
exec "$PY" src/run_native_benchmark.py \
  --models "${MODELS:-pure_soc,pauli_p1,l1swap}" \
  --instances "${INSTANCES:-square16,square36,square64,square100,square196,kagome192,shuriken96,pyrochlore256,er20}" \
  --eps "${EPS:-1e-4}" \
  --device "${PDHCG_DEVICE:-cuda}" \
  --time-limit "${TIME_LIMIT:-600}" \
  --iteration-limit "${ITERATION_LIMIT:-0}" \
  --outdir "${BUNDLE_DIR}/results" \
  --tag "${TAG:-full600}" \
  ${EXTRA_ARGS:-}
