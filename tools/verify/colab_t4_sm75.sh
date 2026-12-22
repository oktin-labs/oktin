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
./target/release/oktin tune --mode dedicated --json
./target/release/oktin eval-kl --json

if [[ -n "${OKTIN_TEST_MODEL:-}" ]]; then
  echo "=== Live GPU Decode Smoke & H2H Bench ($OKTIN_TEST_MODEL) ==="
  ./target/release/oktin run "$OKTIN_TEST_MODEL" "Reply with 4: what is 2+2?"
  if [[ -f benches/h2h/run_h2h.py ]]; then
    SOCK=/tmp/oktin-colab-verify.sock
    ./target/release/oktin up --model "$OKTIN_TEST_MODEL" --device gpu --quant q4 --kv-quant k8v4 --socket "$SOCK" >/tmp/oktin-colab-d.log 2>&1 &
    DPID=$!
    ./target/release/oktin-edge --bind 127.0.0.1:18080 --socket "$SOCK" --no-auth-loopback >/tmp/oktin-colab-e.log 2>&1 &
    EPID=$!
    for _ in $(seq 1 60); do curl -sf http://127.0.0.1:18080/healthz >/dev/null && break; sleep 0.5; done
    python3 benches/h2h/run_h2h.py --engine oktin --url http://127.0.0.1:18080 --model "$(basename "$OKTIN_TEST_MODEL")" --label colab-t4-sm75 --device gpu --quant Q4_G64+k8v4 --runs 3 --out /tmp/oktin_colab_t4_h2h.csv || true
    kill "$EPID" "$DPID" 2>/dev/null || true
    wait "$EPID" "$DPID" 2>/dev/null || true
    rm -f "$SOCK" /tmp/oktin-colab-d.log /tmp/oktin-colab-e.log
  fi
fi
echo "DONE: Colab T4 (sm_75) verification passed."
