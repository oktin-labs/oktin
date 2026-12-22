# Changelog

All notable changes to Oktin are documented in this file.

## [0.1.1] - 2026-12-22

### Added
- **Cross-platform hardware & accelerator auto-detection (`oktin-hw`, `oktin-cuda/build.rs`):**
  - Real RAM detection on Linux (`/proc/meminfo`), macOS (`sysctl` + `vm_stat`), and Windows (`GlobalMemoryStatusEx`).
  - `MetalPreflight::detect()` (`system_profiler SPDisplaysDataType`) and `RocmPreflight::detect()` (`rocminfo`) alongside existing `VulkanPreflight::detect()` in `oktin doctor`.
  - Version-agnostic CUDA `build.rs` auto-detection across `CUDA_HOME`, `CUDA_PATH`, `PATH`, `/usr/local/cuda*`, `/opt/cuda`, and Windows `nvcc.exe` / `lib/x64` / `nvcc -lib`, with explicit `sm_75` fallback warning when `nvidia-smi` is unavailable.
- **Quantization ladder & runtime trait seam (`oktin-core`):**
  - `Q2_I64`–`Q8_G64` block ladder (`G=64`), mixed-precision topology rules, and KL-divergence evaluator with `NaN`/`Inf`/zero sanitization.
  - `OktinRuntime` trait seam (`StreamDelta`, `CancelToken`, `LoadSpec`, `TunePlan`, `TrimReport`).
- **Gateway & CLI upgrades (`oktin-edge`, `oktin-daemon`):**
  - Anthropic Messages API bridge (`POST /v1/messages` JSON + SSE with sampling forwarding and disconnect cancel watcher) and `POST /v1/messages/count_tokens`.
  - `GET /health`, localhost-only Prometheus `GET /metrics`, and `POST /v1/mode` live Elastic Governor switch.
  - `oktin tune`, `oktin eval-kl`, `oktin launch <opencode|claude|pi|hermes|openclaw>`, and `--parallel N` flag handling.
- **Multi-vendor experimental shaders & NVRTC cache:**
  - `backends/vulkan/{q4_gemv.comp,rmsnorm.comp}` (FP64-free), `backends/metal/q4_gemv.metal`, `backends/rocm/q4_gemv.hip`, and `tools/verify/{colab_t4_sm75.sh,sbc_bench.sh,rocm_mi300x.sh}`.
  - Atomic PID/timestamp-scoped PTX disk cache helper in `crates/oktin-cuda/src/nvrtc.rs`.

### Security & Reliability
- Hardened Windows loopback IPC handshake in `oktin-ipc` with per-session `AUTH` token, constant-time comparison, 2-second read timeout, bounded line length (256 B), and empty-token rejection.
- Propagated `ipc.send_request(...)` errors as HTTP `502` on `/v1/messages`, `/v1/mode`, and `/v1/trim`, and extracted shared SSE disconnect cancel helpers in `oktin-edge`.
- Derived `oktin launch` `--bind` address dynamically from `--url` and unified version reporting via `env!("CARGO_PKG_VERSION")`.
- Cleaned stale specification section references and misleading comments across the workspace.

## [0.1.0] - 2026-12-21

- Initial clean-slate Rust + optional CUDA release with direct SafeTensors / `.oktin` loading, `Q4_G64` quantization, `cp.async` prefill, hybrid `k8v4` KV cache, Elastic Resource Governor, `oktin-edge` OpenAI gateway, `ratatui` TUI, and 5-target CI matrix.
