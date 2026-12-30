#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:${PATH}"
SRC_DIR="/mnt/d/coding/emberlite"
# Build on WSL2 ext4 instead of /mnt/d (HDD) for fast incremental builds,
# persisted across WSL restarts under $HOME/.cache.
BUILD_DIR="${HOME}/.cache/emberlite-build"

cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j
echo "Built binaries:"
echo "  ${BUILD_DIR}/emberlite_bench"
echo "  ${BUILD_DIR}/emberlite_inspect"
echo "  ${BUILD_DIR}/emberlite_test_ops"
echo "  ${BUILD_DIR}/emberlite_run"
