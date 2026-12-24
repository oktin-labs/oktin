# Changelog

## [0.1.2] - 2026-12-24

- Pure headless LLM inference engine: removed `oktin-tui`, `oktin-ctx`, `chat` subcommand, and interactive fallback (`117 -> 30` crates, **2.1 MB** binary).
- Strict 4-layer DAG enforced by `crates/oktin-engine/tests/workspace_dag.rs`: added `oktin-protocol` (unified `KvMode`, `TrimLevel`, `RungMap`, `RunReceipt`), `oktin-backend` (18-op `CanonicalOp` + Parity Oracle + hardened `rope_apply`/`gqa_attention`), `oktin-quant`, `oktin-scheduler` (`hybrid_dp.rs`), `oktin-tokenizer`, `oktin-engine`, and `oktin-ffi` (`include/oktin.h`); decoupled `oktin-edge` from `oktin-daemon`.
- Implemented `oktin_backend::ComputeBackend` across all 5 backends (`CpuResidentEngine`, `ResidentCudaEngine`, `RocmTransformerModel`, `MetalTransformerModel`, `VulkanTransformerModel`), unified `KvMode` across CUDA/protocol, and added generic `DaemonState::backend_engine` slot.
- Split `crates/oktin-cuda/src/resident.rs` into 8 modules, replaced production `.unwrap()` with `CudaError`, added `libnvrtc.so` runtime probe & cache tests, and split `crates/oktin-daemon/src/main.rs` into `cli/{mod,help,launch,runs,parity}.rs`.
- `oktin-hw` v2: fixed `io_uring_disabled` integer check, added `MicroArchCaps`, `cgroup v2/v1` limits, bounded CPU `microprobe.rs`, 10 fallback ladders (`plan.rs`), live `BackendKind` probing, and budget-driven adaptive KV guard.
- Hardened poisoned-mutex recovery in `oktin-scheduler`, `oktin-edge`, and `oktin-core`; added Chaos Tests 01–10, per-backend `ParityOracle` tests, expanded `oktin-tokenizer`/`oktin-ffi` tests, and standalone `[workspace]` in `fuzz/Cargo.toml`.
- CLI: added per-command `--help`, `--verify-cache`, `oktin runs`, `oktin parity --all-backends`, `oktin doctor --reprobe`, and stateless `runs.jsonl` receipts.

## [0.1.1] - 2026-12-22

- Cross-platform RAM/accelerator auto-detection (`oktin-hw`, `oktin-cuda/build.rs`), `Q2_I64`–`Q8_G64` ladder, Anthropic `/v1/messages` bridge, `/health`, `/metrics`, `/v1/mode`, `oktin tune`, `eval-kl`, `launch`, hardened Windows loopback IPC, and NVRTC PTX disk cache.

## [0.1.0] - 2026-12-21

- Initial Rust + optional CUDA release with SafeTensors/`.oktin` loading, `Q4_G64`, `cp.async` prefill, `k8v4` KV cache, Elastic Governor, `oktin-edge`, and 5-target CI matrix.
