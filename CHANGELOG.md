# Changelog

## [Unreleased]

- Pure headless LLM inference engine: removed `oktin-tui`, `oktin-ctx`, `chat` subcommand, and interactive fallback (`117 -> 30` crates, **2.1 MB** binary).
- Strict 4-layer DAG enforced by `crates/oktin-engine/tests/workspace_dag.rs`: added `oktin-protocol`, `oktin-backend` (18-op `CanonicalOp` + Parity Oracle), `oktin-quant`, `oktin-scheduler` (`hybrid_dp.rs`), `oktin-tokenizer`, `oktin-engine`, and `oktin-ffi` (`include/oktin.h`); decoupled `oktin-edge` from `oktin-daemon`.
- Split `crates/oktin-cuda/src/resident.rs` into 8 modules and added `libnvrtc.so` runtime probe.
- `oktin-hw` v2: fixed `io_uring_disabled` value check, added `MicroArchCaps`, `cgroup v2/v1` limits, bounded CPU `microprobe.rs`, 10 fallback ladders (`plan.rs`), and live `BackendKind` probing.
- CLI: added per-command `--help`, `--verify-cache`, `oktin runs`, `oktin parity --all-backends`, `oktin doctor --reprobe`, and stateless `runs.jsonl` receipts.
- Added Chaos Tests 01–10 and standalone `[workspace]` in `fuzz/Cargo.toml`.

## [0.1.1] - 2026-12-22

- Cross-platform RAM/accelerator auto-detection (`oktin-hw`, `oktin-cuda/build.rs`), `Q2_I64`–`Q8_G64` ladder, Anthropic `/v1/messages` bridge, `/health`, `/metrics`, `/v1/mode`, `oktin tune`, `eval-kl`, `launch`, hardened Windows loopback IPC, and NVRTC PTX disk cache.

## [0.1.0] - 2026-12-21

- Initial Rust + optional CUDA release with SafeTensors/`.oktin` loading, `Q4_G64`, `cp.async` prefill, `k8v4` KV cache, Elastic Governor, `oktin-edge`, and 5-target CI matrix.
