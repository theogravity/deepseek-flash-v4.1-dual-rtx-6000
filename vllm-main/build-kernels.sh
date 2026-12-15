#!/usr/bin/env bash
# Build the recipe's sm_120 kernels and CPU runtime for the vLLM-main image (torch 2.14, Python 3.14) in a separate directory, so the
# builds inside the pack's recipe/ (for the recipe's own image) stay as they are. docker-compose.yml mounts the two build dirs over
# /opt/recipe/kernels/build and /opt/recipe/cpuexp/build.
#   RECIPE=/mnt/models/dsv41-flash-1214-exl3/recipe env -u SHELLOPTS bash vllm-main/build-kernels.sh
set -euo pipefail
RECIPE=${RECIPE:?set RECIPE to the pack recipe directory}
OUT=${VLLM_MAIN_BUILD_DIR:-$HOME/.cache/dsv41-vllm-main-build}
IMAGE=${IMAGE:-dsv41-flash-vllm-main-sm120}
mkdir -p "$OUT"
rsync -a --delete --exclude build "$RECIPE/kernels/" "$OUT/kernels/"
rsync -a --delete --exclude build "$RECIPE/cpuexp/" "$OUT/cpuexp/"
IMAGE=$IMAGE MAX_JOBS=${MAX_JOBS:-6} bash "$OUT/kernels/build.sh" xmoe xmoe_bulk xmoe_do xmoe_do_i8 fp8ar rowtopk   # not sparse_mla_epilogue / mxfp8_pingpong: only the 2026-11-23 revision uses them, and the epilogue patch is for FlashInfer 0.7.0
IMAGE=$IMAGE bash "$OUT/cpuexp/build.sh"
ls "$OUT/kernels/build" "$OUT/cpuexp/build"
