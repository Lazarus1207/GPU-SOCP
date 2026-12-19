#!/usr/bin/env bash
# Paste directly into the Linux server shell after uploading the bundle to git.
# It clones into /DATA/disk2/zhongyingze, builds native-PSD PDHCG, then starts
# the full 600-second-per-problem benchmark on GPU 4.
set -euo pipefail

export BASE=/DATA/disk2/zhongyingze
export BUNDLE="${BASE}/qmc_pdhcg_native_benchmark"
export PDHCG_DIR="${BASE}/PDHCG-native"
export BUNDLE_REPO="${BUNDLE_REPO:?replace with the GitHub URL of the uploaded bundle}"

mkdir -p "$BASE"
git clone "$BUNDLE_REPO" "$BUNDLE"
bash "$BUNDLE/server_setup.sh" "$BUNDLE"

mkdir -p "$BUNDLE/logs" "$BUNDLE/results"
cd "$BUNDLE"
CUDA_VISIBLE_DEVICES=4 GPU=4 TIME_LIMIT=600 nohup bash run_full.sh "$BUNDLE" \
  > "$BUNDLE/logs/full_gpu4_TIME_LIMIT600.log" 2>&1 &
echo "Full-run PID: $!"
echo "Log: $BUNDLE/logs/full_gpu4_TIME_LIMIT600.log"
