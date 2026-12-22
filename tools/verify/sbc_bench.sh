#!/usr/bin/env bash
set -euo pipefail

# ARM64 SBC verification script (Raspberry Pi 5, Orange Pi 5 RK3588, Jetson Orin Nano).
# Reports OS/arch, CPU SIMD/topology, thermal zones, RAM, and runs Oktin CPU checks.

echo "=== Host ==="
uname -a
echo "=== Memory ==="
grep -E "MemTotal|MemAvailable" /proc/meminfo || true
echo "=== Thermal (°C) ==="
for z in /sys/class/thermal/thermal_zone*/temp; do
  if [[ -r "$z" ]]; then
    raw="$(cat "$z" 2>/dev/null || true)"
    if [[ "$raw" =~ ^-?[0-9]+$ ]]; then
      echo "$(basename "$(dirname "$z")"): $(( raw / 1000 )) C"
    fi
  fi
done || true

echo "=== Building & Testing Oktin ==="
cargo test --workspace
cargo build --release -p oktin-daemon -p oktin-edge

echo "=== Diagnostics ==="
./target/release/oktin doctor
./target/release/oktin tune --mode auto --json
./target/release/oktin eval-kl --json

if [[ -n "${OKTIN_TEST_MODEL:-}" ]]; then
  echo "=== Live CPU Decode Smoke & H2H Bench ($OKTIN_TEST_MODEL) ==="
  ./target/release/oktin run "$OKTIN_TEST_MODEL" "Reply with 4: what is 2+2?"
  if [[ -f benches/h2h/run_h2h.py ]]; then
    SOCK=/tmp/oktin-sbc-verify.sock
    ./target/release/oktin up --model "$OKTIN_TEST_MODEL" --device cpu --quant q4 --socket "$SOCK" >/tmp/oktin-sbc-d.log 2>&1 &
    DPID=$!
    ./target/release/oktin-edge --bind 127.0.0.1:18080 --socket "$SOCK" --no-auth-loopback >/tmp/oktin-sbc-e.log 2>&1 &
    EPID=$!
    for _ in $(seq 1 60); do curl -sf http://127.0.0.1:18080/healthz >/dev/null && break; sleep 0.5; done
    python3 benches/h2h/run_h2h.py --engine oktin --url http://127.0.0.1:18080 --model "$(basename "$OKTIN_TEST_MODEL")" --label sbc-cpu --device cpu --quant Q4_G64 --runs 3 --out /tmp/oktin_sbc_h2h.csv || true
    kill "$EPID" "$DPID" 2>/dev/null || true
    wait "$EPID" "$DPID" 2>/dev/null || true
    rm -f "$SOCK" /tmp/oktin-sbc-d.log /tmp/oktin-sbc-e.log
  fi
fi
echo "DONE: SBC verification passed."
