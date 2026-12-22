#!/usr/bin/env bash
set -euo pipefail

# Google Colab Free T4 (sm_75) verification script for Oktin v0.1
# Usage: bash tools/verify/colab_t4_sm75.sh

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv

echo "=== Building & Testing Oktin (sm_75) ==="
export OKTIN_CUDA_ARCH=sm_75
cargo test --workspace
cargo test -p oktin-cuda --features cuda
cargo build --release -p oktin-daemon --features cuda
cargo build --release -p oktin-edge

echo "=== Doctor & Quant Ladder Self-Eval ==="
./target/release/oktin doctor
./target/release/oktin tune --mode dedicated
./target/release/oktin eval-kl
echo "DONE: Colab T4 (sm_75) verification passed."
