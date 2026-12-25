# How Oktin Works (Architecture)

**In plain English:** Oktin is built like a neat 4-story building. Each floor handles one simple job and only talks to the floors below it. That keeps the app tiny (**1.50 MiB** CUDA / **1.13 MiB** CPU-only), fast, and easy to fix without breaking anything else.

This 4-tier rule is checked automatically by a test ([`crates/oktin-engine/tests/workspace_dag.rs`](../crates/oktin-engine/tests/workspace_dag.rs)).

## The 4 Tiers

| Tier | Crates | What It Does (Plain English) | Technical Role |
| :--- | :--- | :--- | :--- |
| **Tier 0 — Foundations** | `oktin-protocol`, `oktin-hw`, `oktin-kv`, `oktin-loader`, `oktin-quant`, `oktin-scheduler`, `oktin-ipc` | Shared types, private safe logging, hardware & temperature checks, memory saving, model reading, private local socket | DTOs (`KvMode`, `ZdrMode`, `ZdrPolicy`, `TrimLevel`, `ErrorCode`, `EngineError`, `RunReceipt`), `oktin_log!`, `runs.jsonl` helpers, Elastic Governor (`auto`/`shared`/`dedicated`, CPU/mem PSI + thermal step-down, `prefill_chunk >= 32` floor), `power.rs`, KV cache, zero-copy `SafeTensors`/`.oktin` loading, quant math, `BatchScheduler`, private per-UID IPC (`0700` dir / `0600` socket) |
| **Tier 1 — Shared Rulebook** | `oktin-backend`, `oktin-tokenizer` | Makes sure every CPU and GPU gets the exact same math answers, and converts text into numbers (tokens) | 18-op `ComputeBackend` trait (+ `batched_gemm_f32` fallback), `HybridCpuOverflow`, `SamplingConfig`/`sample_logits`, `CanonicalOp`, Parity Oracle, pure BPE tokenizer |
| **Tier 2 — Math Engines** | `oktin-core` (CPU), `oktin-cuda`, `oktin-rocm`, `oktin-metal`, `oktin-vulkan` | Runs the AI model on whatever processor your computer has | SIMD CPU engine (`CoreError`, `GenerateStreamParams`), modular CUDA (`mini_blas_gemm.cu` INT8 `__dp4a` SMEM prefill + BF16 tiled prefill, `cudaDeviceScheduleBlockingSync` default, `libnvrtc.so` JIT, zero dep on `oktin-core`), ROCm/HIP (18 ops), Metal MSL (18 ops), FP64-free Vulkan 1.3 (18 SPIR-V shaders) |
| **Tier 3 — User & App Surfaces** | `oktin-engine`, `oktin-ffi`, `oktin-daemon`, `sidecars/oktin-edge` | The command-line app, libraries for developers, and local API server | Rust SDK (`generate`, `generate_text`; `Auto`/`Cpu` in `v0.1.3`, explicit `backend_unavailable` for unwired GPU `DevicePolicy`), C-ABI (8 symbols in `oktin.h` + RAII `ActiveCancelGuard`), CLI/daemon (`CudaRuntimeState`, `doctor --json`, `zdr`, `bench`, `parity`, `schema`), decoupled OpenAI/Anthropic gateway (`oktin-edge` with connection cap `503`, smuggling/CSRF guards) |

## Quick Map: Where Do I Edit?

| If you want to… | Go to… |
| :--- | :--- |
| Add or change a CLI command or `--help` | `crates/oktin-daemon/src/cli/` |
| Change an HTTP/SSE route or security guard | `sidecars/oktin-edge/src/` |
| Edit shared settings, `oktin_log!`, or `runs.jsonl` | `crates/oktin-protocol/src/lib.rs` |
| Fix `SafeTensors` or `.oktin` model loading | `crates/oktin-loader/src/` |
| Tune CPU/GPU kernels or 18-op math parity | `crates/oktin-{cuda,rocm,metal,vulkan}/` or `crates/oktin-core/` |
| Adjust KV cache eviction or memory cleanup | `crates/oktin-kv/src/` |
| Tune VRAM budget, Elastic Governor, or laptop cooling | `crates/oktin-hw/src/` |
| Update private local socket rules (`0700`/`0600`) | `crates/oktin-ipc/src/lib.rs` |
| Change the C library wrapper | `crates/oktin-ffi/src/` + `crates/oktin-ffi/include/oktin.h` |
