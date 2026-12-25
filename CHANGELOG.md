# Changelog

## [0.1.2] - 2026-12-25

- Pure headless LLM inference engine: removed `oktin-tui`, `oktin-ctx`, `chat` subcommand, and interactive fallback (`117 -> 30` crates, **1.5 MB** CUDA / **1.2 MB** CPU-only binary).
- Strict 4-layer DAG enforced by `crates/oktin-engine/tests/workspace_dag.rs` (including blocking `backend -> oktin-core`): added `oktin-protocol` (unified `KvMode`, `ZdrMode`, `ZdrPolicy`, `ErrorCode`, `SpeculativeStats`, `TrimLevel`, `RungMap`, `RunReceipt`, volatile zeroizers), `oktin-backend` (18-op `CanonicalOp` + Parity Oracle + `HybridCpuOverflow` trait + `SamplingConfig`/`sample_logits`), `oktin-quant`, `oktin-scheduler` (`hybrid_dp.rs`), `oktin-tokenizer`, `oktin-engine`, and `oktin-ffi` (`include/oktin.h`); decoupled `oktin-edge` from `oktin-daemon` and `oktin-cuda` from `oktin-core`.
- 18/18 cross-vendor shader/kernel parity: Vulkan 1.3 (18 FP64-free SPIR-V shaders validated by `glslangValidator`), AMD ROCm/HIP (18 ops + explicit `hipStream_t` + online softmax), Apple Silicon Metal MSL (18 ops + `hasUnifiedMemory` guard), and CUDA flagship kernels (`libnvrtc.so` in-memory `dlsym` JIT, `oktin_turbo_fwht_rotate_f32`, `oktin_cuda_l2_pin_window`/`reset`, `oktin_q4_unpack_magic_bf16`, `oktin_cuda_sm_version`/`supports_tma_wgmma`, `MultiSeqKvPool`).
- ZDR-by-default (`ZdrMode::Strict`): `cold_dir = None`, `runs.jsonl` gated behind `--zdr-mode standard --allow-runs-log`, `allow_prefix_cache` enforced inside `TransformerEngine`, `OKTIN_OFFLINE=1` network guard, no `/tmp` fallback, and `crates/oktin-engine/tests/zdr_canary.rs`.
- Modularized codebase (`helpers.rs`, `safetensors.rs`, `math_ops.rs`, `tests.rs`, `cpu_engine/{cpu_pool,cpu_resident}.rs`, `dispatch.rs`, `cli/{bench,cache,doctor,help,launch,models,ops,parity,zdr}.rs`), zero runtime `.unwrap()`/`.expect()`, and `[workspace.lints.clippy]` (`todo = "deny"`, `unimplemented = "deny"`).
- Added NVML/RAPL power & thermal telemetry (`crates/oktin-hw/src/power.rs`), `oktin bench [--soak N] --json`, `zdr`, `health`, `monitor`/`top`, `metrics`, `cache`, `schema`, `docs/{ARCHITECTURE,ZDR_POLICY,EMBEDDER_GUIDE}.md`, and `examples/wrappers/*`.
- Minor v0.1.2 polish:
  - **Rust 1.101 / Edition 2024 & binary shrink:** Upgraded workspace & fuzz crate to Rust 1.101 / Edition 2024, enabled `lto = "fat"` + `panic = "abort"` + `-Xfatbin=-compress-all` (`oktin` **1.5 MB** CUDA+NVRTC / **1.2 MB** CPU-only, `liboktin_ffi.so` **777 KB**, `oktin-edge` **451 KB**), consolidated 5 small CLI modules into `cli/ops.rs`, and removed unreferenced `scripts/verify_hardware.sh`.
  - **Performance & architecture:** CUDA BF16 `uint4` GEMV + `BM=4` register-tiled matmul (3.3×–4.3× faster TTFT), batched Hybrid Prefill for 7B+ (3.09× faster TTFT), reusable CUDA scratch buffers (`host_logits_scratch`, `host_hidden_scratch`, `recent_unique_scratch`), CPU `CpuDecodeScratch` + online softmax + `rmsnorm_inplace` + 4-row AVX-512F/AVX2 BF16 + ISA-gated `PreparedInput` (80+ tok/s Q4, 3.25× faster BF16 TTFT), zero-clone BPE merges, and 256-byte LUT JSON grammar.
  - **Reliability, security & embedder hardening:** SafeTensors path-traversal & 100 MiB header cap, `.kv` OOM/overflow & atomic writes, `avx512vnni`/`avx512f` guard, cgroup memory limit, CUDA Graph stream safety, ROCm/Metal/Vulkan leak & sync fixes, `BatchScheduler` `Condvar` + poison recovery, strict ZDR enforcement + RAII zeroize, `OktinEngine::generate_text`, C-ABI `oktin_engine_generate_text` + `catch_unwind`, and `oktin-edge` `HTTP 431` header guard + `502`/SSE error propagation + per-request sampling isolation.

## [0.1.1] - 2026-12-22

- Cross-platform RAM/accelerator auto-detection (`oktin-hw`, `oktin-cuda/build.rs`), `Q2_I64`–`Q8_G64` ladder, Anthropic `/v1/messages` bridge, `/health`, `/metrics`, `/v1/mode`, `oktin tune`, `eval-kl`, `launch`, hardened Windows loopback IPC, and NVRTC PTX disk cache.

## [0.1.0] - 2026-12-21

- Initial Rust + optional CUDA release with SafeTensors/`.oktin` loading, `Q4_G64`, `cp.async` prefill, `k8v4` KV cache, Elastic Governor, `oktin-edge`, and 5-target CI matrix.
