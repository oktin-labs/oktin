# Oktin Architecture

Oktin is a pure, headless LLM inference engine written in Rust with a strict 4-tier monotonic dependency DAG (enforced by `crates/oktin-engine/tests/workspace_dag.rs`).

## Layer Map

| Tier | Crates | Role |
| :--- | :--- | :--- |
| **Tier 0 — Leaf Foundations** | `oktin-protocol`, `oktin-hw`, `oktin-kv`, `oktin-loader`, `oktin-quant`, `oktin-scheduler`, `oktin-ipc` | Canonical DTOs (`KvMode`, `ZdrMode`, `ZdrPolicy`, `SpeculativeStats`, `TrimLevel`, `ErrorCode`, `DEFAULT_MAX_TOKENS`), hardware probing + power/thermal (`power.rs`) + fallback ladders, KV cache, zero-copy `SafeTensors` (`safetensors.rs`) / `.oktin` loading, quant math, scheduling, IPC framing |
| **Tier 1 — Backend Contract** | `oktin-backend`, `oktin-tokenizer` | 18-op `ComputeBackend` trait, `HybridCpuOverflow` trait, `SamplingConfig`/`sample_logits`, `CanonicalOp`, Parity Oracle, pure BPE tokenizer |
| **Tier 2 — Compute Backends** | `oktin-core` (CPU), `oktin-cuda`, `oktin-rocm`, `oktin-metal`, `oktin-vulkan` | SIMD CPU engine (`math_ops.rs`, `cpu_engine/{cpu_pool,cpu_resident}.rs`, `CpuDecodeScratch`), modular CUDA (+ `libnvrtc.so` JIT + `MultiSeqKvPool`, zero dep on `oktin-core`), ROCm/HIP (18 ops), Metal MSL (18 ops), FP64-free Vulkan 1.3 (18 SPIR-V shaders) |
| **Tier 3 — Facade & Surfaces** | `oktin-engine`, `oktin-ffi`, `oktin-daemon`, `sidecars/oktin-edge` | Rust SDK (`generate`, `generate_text`), C-ABI (8 symbols in `oktin.h`), CLI/daemon (`dispatch.rs`, `cli/{bench,cache,doctor,help,launch,models,ops,parity,zdr}.rs`), decoupled OpenAI/Anthropic gateway (`helpers.rs`) |

## Where Do I Edit?

| Task / Bug Area | Location |
| :--- | :--- |
| Add/modify a CLI command or `--help` | `crates/oktin-daemon/src/cli/` |
| Fix an HTTP/SSE route | `sidecars/oktin-edge/src/` |
| Edit `KvMode`, `ZdrMode`, `TrimLevel`, `ErrorCode`, `DEFAULT_MAX_TOKENS` | `crates/oktin-protocol/src/lib.rs` |
| Debug `SafeTensors` or `.oktin` loading | `crates/oktin-loader/src/` |
| Debug backend kernels or 18-op parity | `crates/oktin-{cuda,rocm,metal,vulkan}/` or `crates/oktin-core/` |
| Debug KV eviction / purge | `crates/oktin-kv/src/` |
| Debug VRAM budget, `io_uring`, or fallback ladders | `crates/oktin-hw/src/` |
| Debug C-ABI wrapper | `crates/oktin-ffi/src/` + `crates/oktin-ffi/include/oktin.h` |
