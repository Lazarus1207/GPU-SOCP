#!/usr/bin/env bash
# Deploy the uploaded benchmark bundle to /DATA/disk2/zhongyingze via git.
# Set BUNDLE_REPO to the GitHub URL after uploading this folder.
set -euo pipefail

BASE="${BASE:-/DATA/disk2/zhongyingze}"
BUNDLE="${BUNDLE:-${BASE}/qmc_pdhcg_native_benchmark}"
PDHCG_DIR="${PDHCG_DIR:-${BASE}/PDHCG-native}"
PDHCG_COMMIT="${PDHCG_COMMIT:-0055bed82bef9c08dbb2c4cf5d625e67f3bf2aba}"

mkdir -p "$BASE"
if [[ ! -d "$BUNDLE/.git" ]]; then
  git clone "${BUNDLE_REPO:?set BUNDLE_REPO to the git URL of the uploaded bundle}" "$BUNDLE"
fi
bash "$BUNDLE/server_setup.sh" "$BUNDLE"

mkdir -p "$BUNDLE/logs" "$BUNDLE/results"
cd "$BUNDLE"
CUDA_VISIBLE_DEVICES=4 GPU=4 nohup bash run_full.sh "$BUNDLE" \
  > "$BUNDLE/logs/full_gpu4_TIME_LIMIT600.log" 2>&1 &
echo "Full-run PID: $!"
echo "Log: $BUNDLE/logs/full_gpu4_TIME_LIMIT600.log"
