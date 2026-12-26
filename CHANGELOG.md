# Changelog

All notable changes to Oktin are documented here, separated into **Added** (new features) and **Fixed** (bug fixes, security hardening, thermal/stability fixes, and cleanup).

## [0.1.3] - 2026-12-25

### Added

- **Mini-LLM-BLAS CUDA prefill kernels (`mini_blas_gemm.cu`):** Clean-room zero-`cuBLAS` INT8 `__dp4a` double-buffered SMEM Q4_G64 prefill (`oktin_mini_blas_q4_dp4a_prefill`, **1.86×–4.80× faster**, up to **9.25 TF/s** on `RTX 3050 Laptop GPU` for `M >= 32`; parity vs DP4A `1.79e-7..2.98e-7`) and BF16 tiled prefill (`oktin_mini_blas_bf16_prefill_gemm`, **1.45×–1.73× faster** for `M > 64`), plus `ComputeBackend::batched_gemm_f32` default fallback and `benches/mini_blas_sweep.rs`.
- **Adaptive 128-token GPU prefill & thermal-aware Elastic Governor:** Raised GPU prefill chunking to `128` tokens with lazy scratch allocation (`13.98 MiB` 1.5B / `17.51 MiB` 3B); added `compute_governor_plan_with_cpu` combining CPU PSI, memory PSI, and thermal readings with OS priority softening (`nice +5` / `QOS_CLASS_UTILITY` / `EcoQoS`).
- **ZDR-safe structured logger (`oktin_log!`):** Zero-dependency logger in `oktin-protocol` supporting plain `key=value` and `OKTIN_LOG_FORMAT=json` with control-character sanitization and a ZDR log canary test (`crates/oktin-engine/tests/zdr_canary.rs`).
- **Supply chain & reproducible builds:** `--locked` enforced across all CI/matrix/release commands, Rust `1.101` pinned in `release-assets.yml`, deterministic CycloneDX 1.5 SBOM (`scripts/generate_sbom.py` using `uuid.uuid5`), SLSA build provenance attestation (`actions/attest-build-provenance@v2`), binary size gate (`<= 1.4 MiB` CPU-only), `SOURCE_DATE_EPOCH` + `--remap-path-prefix` + dual-`CARGO_TARGET_DIR` reproducibility smoke test, Lockfile Review Policy, and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
- **Gateway, CLI & FFI ergonomics:** `oktin doctor --json` (`oktin.doctor.v1`) with hardware-tailored `[Tip] Recommended:` guidance, transport-level admission control (`--max-connections N`, default `256`, `HTTP 503`) in `oktin-edge`, synthetic SafeTensors E2E lifecycle test in `oktin-ffi`, and negative DAG test in `workspace_dag.rs`.
- **ARM64 NEON / dotprod kernels (`oktin-core`):** Added runtime-dispatched `dot_q4_g64_aarch64_dotprod`, `dot_q4_g64_aarch64_neon`, `dot_bf16_f32_neon`, `dot_bf16_4rows_neon`, and `dot_f32_f32_neon` kernels using `OnceLock`-cached CPU feature detection (CI-compiled on `aarch64`, awaiting physical ARM64 receipt).
- **Community & ecosystem:** [`scripts/verify_hardware.sh`](scripts/verify_hardware.sh) (sanitized JSON + Markdown receipt generator), [`.github/ISSUE_TEMPLATE/benchmark_receipt.yml`](.github/ISSUE_TEMPLATE/benchmark_receipt.yml) (now including Raspberry Pi 4B), and Hugging Face *Local Apps* upstream submission ([PR #3133](https://github.com/huggingface/huggingface.js/pull/3133), [`docs/HF_LOCAL_APPS.md`](docs/HF_LOCAL_APPS.md)).
- **Verified local benchmarks (`RTX 3050 Laptop GPU` 4 GiB, Q4, 3-run median):** `qwen2.5-coder-1.5b` long (~256 tok) `p50 TTFT` `601.45 ms` → **`204.67 ms`** (**2.94× faster**, CPU temp **`75 °C`**, short **167.28 tok/s** at **`67 °C`**); `qwen2.5-3b-instruct` long (~256 tok) `p50 TTFT` `1,267.38 ms` → **`459.33 ms`** (**2.76× faster**, CPU temp **`82 °C`**, short **90.86 tok/s** at **`73 °C`**).
- **Release binaries:** `oktin` **1,183,696 B** (`1.13 MiB`, CPU-only, bit-for-bit reproducible) / **1,578,688 B** (`1.50 MiB`, CUDA+NVRTC), `oktin-edge` **476,024 B** (`465 KiB`), `liboktin_ffi.so` **791,200 B** (`773 KiB`), `30` crates total.

### Fixed

- **CUDA CPU spin-wait overheat:** Enabled `cudaDeviceScheduleBlockingSync` by default (`OKTIN_CUDA_SPIN=1` opt-in), eliminating CUDA's 100% CPU spin-wait during GPU sync and cutting laptop CPU temperature by **13 °C–27 °C** (from `94–95 °C` down to `67–82 °C`).
- **Governor prefill cliff under thermal pressure:** Kept `prefill_chunk >= 32` under thermal backoff in `Auto`/`Dedicated` modes (using `yield_ms` `2–4 ms` instead of dropping to `16` tokens and falling off the SMEM `__dp4a` efficiency cliff).
- **Private IPC socket & directory hardening:** Removed the last hardcoded `/tmp/oktin.sock` fallback in favor of `OKTIN_SOCKET` → `$XDG_RUNTIME_DIR/oktin/oktin.sock` (`0700` dir) → private per-UID `$TMPDIR/oktin-<uid>/oktin.sock`; `IpcServer::bind_at` validates symlink-free ownership and `mode & 0o077 == 0` for `oktin`/`oktin-*` and newly created directories.
- **HTTP smuggling & localhost CSRF guards (`oktin-edge`):** Rejected `Transfer-Encoding` (`501`), duplicate/invalid `Content-Length` (`400`), and cross-origin browser `Origin:` requests (`403`) in `--no-auth-loopback` mode; stripped `Access-Control-Allow-Origin: *` on loopback no-auth preflight `OPTIONS`; deduplicated `MAX_BODY_BYTES`.
- **Fail-closed installers (`install.sh`, `install.ps1`):** Refused unverified pre-built downloads when `SHA256SUMS.txt` is missing/mismatched or hash tools are absent (opt-in `--allow-unverified` / `-AllowUnverified`); added `--locked` to source-build fallbacks and updated `--version` examples to `v0.1.3`.
- **Code hygiene, telemetry & lightweight pruning:** Deduplicated `TrimLevel`, `EngineError`→`CoreError`, and `runs.jsonl` helpers; consolidated `DaemonState` CUDA fields into `CudaRuntimeState`; added RAII `ActiveCancelGuard` in `oktin-ffi`; added `// SAFETY:` comments, `checked_mul` byte-size guards, CUDA launcher NULL/unsigned-grid guards, and `< 0x20` escaping in `escape_json`; fixed `workspace_dag.rs` `cargo metadata` parsing; removed `#[allow(...)]` pragmas (**`0`** remaining); pruned 3 losing CUDA kernels from `mini_blas_gemm.cu` (**-27.6 KiB** binary shrink); fixed `vram_mb`/`rss_mb` reporting in CUDA `RunReceipt`, pure-JSON `oktin doctor --reprobe --json` stdout, `oktin schema` version string, `oktin-edge --help` socket path, `scripts/verify_hardware.sh` `sed` delimiter bug, least-privilege CI `permissions:`, and `fuzz/Cargo.lock` sync to `0.1.3`.
- **Explicit GPU error in `oktin-engine`:** Returned `backend_unavailable` for explicit GPU `DevicePolicy` instead of silently running CPU.
- **SBC RAM budget (`oktin-hw`):** Clamped `SharedDevice` OS reserve to `[512, 2048]` MiB on systems with `<= 8 GiB` RAM (e.g., Raspberry Pi 4B/5, 2–8 GiB SBCs) instead of the `4096` MiB floor, preventing 4 GiB boards from losing all model budget; added 3 SBC unit tests.
- **Honesty note:** Non-NVIDIA backends (Vulkan 1.3, AMD ROCm/HIP, Apple Metal) and physical ARM64 hardware remain *CI-checked, awaiting hardware receipts*.

## [0.1.2] - 2026-12-25

### Added

- **Pure headless LLM inference engine & strict 4-layer DAG:** Removed `oktin-tui`, `oktin-ctx`, `chat` subcommand, and interactive fallback (`117 -> 30` crates, **1.50 MiB** CUDA / **1.13 MiB** CPU-only baseline); added `oktin-protocol`, `oktin-backend` (18-op `CanonicalOp` + Parity Oracle + `HybridCpuOverflow`), `oktin-quant`, `oktin-scheduler` (`hybrid_dp.rs`), `oktin-tokenizer`, `oktin-engine` (`generate`, `generate_text`), and `oktin-ffi` (`oktin_engine_generate_text` + `include/oktin.h`).
- **18/18 cross-vendor shader/kernel parity:** Vulkan 1.3 (18 FP64-free SPIR-V shaders validated by `glslangValidator`), AMD ROCm/HIP (18 ops + explicit `hipStream_t` + online softmax), Apple Silicon Metal MSL (18 ops + `hasUnifiedMemory` guard), and CUDA flagship kernels (`libnvrtc.so` in-memory `dlsym` JIT, `oktin_turbo_fwht_rotate_f32`, `oktin_cuda_l2_pin_window`/`reset`, `oktin_q4_unpack_magic_bf16`, `MultiSeqKvPool`).
- **ZDR-by-default (`ZdrMode::Strict`):** `cold_dir = None`, `runs.jsonl` gated behind `--zdr-mode standard --allow-runs-log`, `allow_prefix_cache` enforced in `TransformerEngine`, `OKTIN_OFFLINE=1` network guard, and `crates/oktin-engine/tests/zdr_canary.rs`.
- **Performance optimizations:** Rust `1.101` / Edition `2024`, `lto = "fat"` + `panic = "abort"` + `-Xfatbin=-compress-all`, CUDA BF16 `uint4` GEMV + `BM=4` register-tiled matmul (3.3×–4.3× faster TTFT), batched Hybrid Prefill for 7B+ (3.09× faster TTFT), reusable CUDA/CPU scratch buffers (`CpuDecodeScratch`), online softmax, 4-row AVX-512F/AVX2 BF16, zero-clone BPE merges, and 256-byte LUT JSON grammar.
- **Telemetry, CLI & docs:** NVML/RAPL power & thermal telemetry (`power.rs`), `oktin bench [--soak N] --json`, `zdr`, `health`, `monitor`/`top`, `metrics`, `cache`, `schema`, `docs/{ARCHITECTURE,ZDR_POLICY,EMBEDDER_GUIDE}.md`, and `examples/wrappers/*`.

### Fixed

- **Security & reliability hardening:** SafeTensors path-traversal blocking & 100 MiB header cap, `.kv` OOM/overflow & atomic writes, `avx512vnni`/`avx512f` guard, cgroup memory limit, CUDA Graph stream safety, ROCm/Metal/Vulkan leak & sync fixes, `BatchScheduler` `Condvar` + poison recovery, strict ZDR enforcement + RAII zeroize, `oktin-ffi` `catch_unwind`, and `oktin-edge` `HTTP 431` header guard + `502`/SSE error propagation + per-request sampling isolation.
- **Build & modularity cleanup:** Modularized core/daemon/edge files, enforced `[workspace.lints.clippy]` (`todo = "deny"`, `unimplemented = "deny"`), eliminated runtime `.unwrap()`/`.expect()`, consolidated small CLI modules into `cli/ops.rs`, and decoupled `oktin-edge` from `oktin-daemon` and `oktin-cuda` from `oktin-core`.

## [0.1.1] - 2026-12-22

### Added

- **Hardware & quant ladder:** Cross-platform RAM/accelerator auto-detection (`oktin-hw`, `oktin-cuda/build.rs`) and `Q2_I64`–`Q8_G64` quantization ladder.
- **API & CLI surfaces:** Anthropic `/v1/messages` bridge, `/health`, `/metrics`, `/v1/mode`, `oktin tune`, `eval-kl`, `launch`, and NVRTC PTX disk cache.

### Fixed

- **Windows IPC hardening:** Replaced unauthenticated loopback IPC with hardened constant-time token-authenticated loopback on Windows.

## [0.1.0] - 2026-12-21

### Added

- **Initial release:** Pure Rust + optional CUDA LLM inference engine with SafeTensors/`.oktin` loading, `Q4_G64`, `cp.async` prefill, `k8v4` KV cache, Elastic Governor, `oktin-edge`, and 5-target CI matrix.
