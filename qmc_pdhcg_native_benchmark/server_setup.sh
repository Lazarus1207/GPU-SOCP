#!/usr/bin/env bash
# Clean native-PSD PDHCG build and QMC native benchmark deployment.
# Run from the extracted benchmark directory, or pass the directory as $1.
set -euo pipefail

BUNDLE_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BUNDLE_DIR="$(cd "$BUNDLE_DIR" && pwd)"
PDHCG_DIR="${PDHCG_DIR:-${BUNDLE_DIR}/vendor/PDHCG}"
PDHCG_COMMIT="${PDHCG_COMMIT:-0055bed82bef9c08dbb2c4cf5d625e67f3bf2aba}"
PY="${PY:-python3}"
VENV_DIR="${VENV_DIR:-${BUNDLE_DIR}/.venv}"
FORCE_RECLONE="${FORCE_RECLONE:-0}"

echo "[SETUP] bundle=${BUNDLE_DIR}"
echo "[SETUP] PDHCG=${PDHCG_DIR} commit=${PDHCG_COMMIT}"
echo "[SETUP] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

command -v git >/dev/null || { echo "git not found" >&2; exit 1; }
command -v cmake >/dev/null || { echo "cmake not found" >&2; exit 1; }
command -v ninja >/dev/null || { echo "ninja not found; install ninja-build" >&2; exit 1; }
command -v nvcc >/dev/null || { echo "nvcc not found; add CUDA toolkit bin to PATH" >&2; exit 1; }

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  "${PY}" -m venv "${VENV_DIR}"
fi
PY="${VENV_DIR}/bin/python"
"$PY" -m pip install --upgrade pip setuptools wheel
"$PY" -m pip install numpy scipy pybind11 scikit-build-core ninja

if [[ "${FORCE_RECLONE}" == "1" && -d "${PDHCG_DIR}" ]]; then
  rm -rf "${PDHCG_DIR}"
fi
if [[ ! -d "${PDHCG_DIR}/.git" ]]; then
  mkdir -p "$(dirname "${PDHCG_DIR}")"
  git clone https://github.com/pdhcg/PDHCG.git "${PDHCG_DIR}"
fi
git -C "${PDHCG_DIR}" fetch --all --tags
git -C "${PDHCG_DIR}" checkout "${PDHCG_COMMIT}"
git -C "${PDHCG_DIR}" submodule update --init --recursive
echo "[SETUP] PDHCG HEAD: $(git -C "${PDHCG_DIR}" rev-parse HEAD)"

cd "${PDHCG_DIR}"
"$PY" -m pip install --no-build-isolation -e ".[cvxpy]"

cd "${BUNDLE_DIR}"
PYTHONPATH="${BUNDLE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" "$PY" -c \
  'import pdhcg; print("PDHCG devices:", pdhcg.built_devices(), "default:", pdhcg.default_device())'

echo "[DONE] server setup complete"
