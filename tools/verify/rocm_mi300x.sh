#!/usr/bin/env bash
set -euo pipefail

# Experimental ROCm MI300X verification script (AMD AI Developer Cloud).
# Checks rocminfo/hipcc and compiles Oktin's experimental Q4_G64 HIP kernel.

echo "=== ROCm Device Info ==="
command -v rocminfo >/dev/null && (rocminfo | grep -E "Marketing Name|Name:" | head -n 20 || true) || echo "rocminfo not found"

if command -v hipcc >/dev/null 2>&1; then
  echo "=== Compiling backends/rocm/q4_gemv.hip ==="
  hipcc -O3 -c backends/rocm/q4_gemv.hip -o /tmp/oktin_q4_gemv_hip.o
  rm -f /tmp/oktin_q4_gemv_hip.o
  echo "DONE: HIP kernel compiled cleanly."
else
  echo "hipcc not found; install ROCm toolkit to compile backends/rocm/q4_gemv.hip."
  exit 1
fi
