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
./target/release/oktin tune --mode auto
./target/release/oktin eval-kl
echo "DONE: SBC verification passed."
