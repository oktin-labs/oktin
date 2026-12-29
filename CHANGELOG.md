# Changelog

All notable changes to Oktin are documented here, separated into **Added** (new features) and **Fixed** (bug fixes, security hardening, thermal/stability fixes, and cleanup).

## [Unreleased]

### Fixed

- **ROCm `doctor` text & Windows wheel SDK archiver (thanks `@mhndayesh`, #54):** `oktin doctor` no longer reports "NVIDIA GPU detected, use `--features cuda`" on AMD builds (it now distinguishes `gfx*` GPUs, reports `--features rocm`, and shows HIP-runtime detection in the ROCm line), and `crates/oktin-rocm/build.rs` also looks for `llvm-ar.exe` under `<root>\lib\llvm\bin\` (ROCm wheel SDK layout). Not yet verified on AMD hardware.
- **ROCm `--features rocm` build, `cmd_up` GPU gate & Q/K/V/O attention bias (thanks `@mhndayesh`, #54):** Fixed 12 API-drift compile errors in `crates/oktin-daemon/src/rocm_loader.rs` (`TensorDtype`, `weights_slice()`, self-contained `f16_bits_to_f32()`, `Option<usize>` `head_dim`, `u32`→`usize` casts) and moved pure-Rust loader helpers out of `#![cfg(feature = "rocm")]` with unit tests so default CI guards against future drift; changed `cmd_up` in `crates/oktin-daemon/src/main.rs` from `not(feature = "cuda")` to `not(any(feature = "cuda", feature = "rocm"))` so `--features rocm` honors `--device gpu`/`auto`; and added optional `q_bias`/`k_bias`/`v_bias`/`o_bias` support in `RocmTransformerLayer` and `RocmTransformerModel::forward_token()` (needed for Qwen2-family models). Verified coherent `Qwen2.5-0.5B-Instruct` output on RX 9070 XT (`gfx1201`).
- **ROCm VRAM-resident decode path, `MemoryStats` wiring & warning cleanup (thanks `@mhndayesh`, #54):** Moved ROCm norms, biases, KV cache (`d_k_caches`/`d_v_caches` with on-device `oktin_hip_memcpy_d2d` growth), and pre-allocated decode scratch (`RocmDecodeScratch`) onto VRAM so `RocmTransformerModel::forward_token()` runs entirely on-device with 1 H2D embed upload, 1 `hipDeviceSynchronize`, and 1 D2H logits download per token (down from ~250 sync/alloc round-trips per token); cached `warpSize` in `oktin_hip_q4_g64_gemv` / `oktin_hip_bf16_gemv`; extended `run_live_hip_parity()` to 8 live HIP ops (adding `rope_apply` and `gqa_attention_kv`); wired `state.backend_engine` into `Method::MemoryStats`, `Method::SessionClear`, and `Method::Trim` so `oktin bench --json` reports real ROCm `weights_mb`, `kv_cache_mb`, and `vram_mb`; and silenced the `unused_mut` warning in `main.rs` on `--features rocm` builds. Live RX 9070 XT benchmark re-run pending on #54.

## [0.1.4.1] - 2026-12-29

### Added

- **ROCm Daemon Dispatch & Live HIP Parity (`oktin-rocm`, `oktin-daemon`, #65):**
  - Added `crates/oktin-daemon/src/rocm_loader.rs` (`#[cfg(feature = "rocm")]`) to pack SafeTensors weights into the `Q4_G64` layout expected by `backends/rocm/q4_gemv.hip` and load `RocmTransformerModel` into `state.backend_engine`; `dispatch.rs` calls `be.trim()` before `be.prefill(token_ids)`.
  - Bound `oktin_hip_swiglu_silu_mul`, `oktin_hip_add_inplace_f32`, `oktin_hip_argmax_sample`, and `oktin_hip_rep_penalty` in `crates/oktin-rocm/src/lib.rs`, and added `run_live_hip_parity()` (6 live HIP kernels vs CPU reference, tolerance `1e-4`), invoked by `oktin parity --all-backends` on `--features rocm` builds.
  - Added `detect_active_gpu_banner()` in `crates/oktin-daemon/src/main.rs` (CUDA then ROCm) to report the real active AMD GPU and free VRAM in the startup banner, removed the obsolete `rocm_dispatch_unwired` warning, and added an explicit `gpu_fallback_to_cpu` warning if `--device gpu` falls back with no GPU engine loaded.
  - *Honesty note:* verified via `cargo fmt`, `cargo clippy` (default & `--features cuda,nvrtc`), and `cargo test --locked --workspace` on an RTX 3050 host; live AMD `--features rocm` daemon verification is pending on Issue #54 (`@mhndayesh`, RX 9070 XT `gfx1201`).

### Fixed

- **`oktin-edge` usage parsing, `stream` flag & IPC error handling (#72, thanks `@brianluby`):**
  - Added `parse_done_usage()` to slice the nested `"usage"` object at all six `done` sites so API responses and tenant metering no longer silently report `0` / `$0.00`.
  - Added `parse_top_level_bool()` so a nested `"stream":true` inside a chat message can no longer spoof top-level `"stream":false` on `/v1/chat/completions` or `/v1/messages`.
  - Buffered routes now return `HTTP 502` and SSE routes emit an `api_error` event (`+ [DONE]` on OpenAI) when the daemon IPC stream fails or closes before `done`/`error`/`cancelled`.
- **`oktin-edge` DNS-rebind `Host` guard & `/v1/embeddings` input cap (#73, #78, thanks `@brianluby`):**
  - Added `is_loopback_host()` validation in no-auth loopback mode (blocking rebound non-loopback `Host` headers and missing `Host` with `403`, plus strict digit-only port validation for bracketed `[::1]:port`).
  - Capped `/v1/embeddings` input arrays at `MAX_EMBED_INPUTS = 2048` with `HTTP 400` before IPC work.
  - Updated `spawn_embed_daemon` mock in `edge_hardening_regression.rs` to return `format_delta` + `format_done` on `Method::InferStream` (#78).
- **`oktin-hw` unknown-RAM sentinel overflow (#74, thanks `@brianluby`):**
  - Used `saturating_mul` for `avail_ram_mb * 4` (`governor.rs`) and `base_ram * 92` (`lib.rs`) so unreadable `/proc/meminfo` (`u64::MAX`) no longer panics/aborts in containers or wraps in release builds.
- **Release CI & Docs Hygiene (#67, #68, #70, #78):**
  - Added `timeout-minutes: 15` and `continue-on-error` for `macos-latest` in `.github/workflows/release-assets.yml` so stalled macOS runners never block Linux/Windows release assets.
  - Aligned GitHub Actions updates via `dev`: `actions/labeler@v7`, matched `actions/upload-artifact@v7` + `actions/download-artifact@v7`, and kept `dtolnay/rust-toolchain@1.101` pinned (reverted nonexistent `1.120`).
  - Added `contrib.rocks` ~72h CDN cache note in `README.md` and synced docs for ROCm dispatch/parity.
  - *SemVer note:* `Cargo.toml` crate version remains `0.1.4` because Cargo/SemVer requires three-component versions (`MAJOR.MINOR.PATCH`); `v0.1.4.1` is the patch release tag.

## [0.1.4] - 2026-12-28

### Added

- **CUDA `sm_61` (Pascal) & `TU116/TU117` non-HMMA hardening (`oktin-cuda`):** Added `classify_gpu_caps()` to distinguish Turing non-HMMA cards (`GTX 16*`, `MX450/550`, `T400..T2000`) and Pascal (`sm_61`) as `has_dp4a: true, has_tensor_cores: false`; lowered minimum CUDA check to `sm_61+`; added `nvcc --list-gpu-arch` filtering, `OKTIN_CUDA_ARCH=all`, multi-GPU compute cap deduplication, and PTX forward-compat (`+compute_XX`) in `crates/oktin-cuda/build.rs`.
- **Zero-NCCL Multi-GPU pipeline primitives (`oktin-cuda`, `oktin-engine`):** Added `CudaDeviceInfo::detect_all()`, `plan_multi_gpu_layer_split()` (VRAM-proportional with heterogeneous GPU support and CPU overflow), device-aware `DeviceBuf::alloc_on`/`upload_bytes_on` with safe cross-device `Drop`, `InterGpuBridge` (`cudaMemcpyPeerAsync` + events with pinned host staging fallback), `DevicePolicy::MultiGpu`, and CLI flags `--devices <0,1>` / `--gpu-split <auto|50,50>`. Surfaces `gpus` array + `has_tensor_cores`/`has_dp4a` in `oktin doctor --json` (*unit- and topology-tested; awaiting 2+ GPU hardware receipt*).
- **Model Compatibility v2 (`oktin-loader`, `oktin-core`, `oktin-cuda`):**
  - Added `ModelArch::Gemma2`, `ModelArch::Mixtral`, `ModelArch::Qwen2Moe`, `ActivationKind`, and extended `ArchDescriptor` (`rmsnorm_unit_offset`, `scale_embeddings`, `has_sandwich_norm`).
  - Added `Phi-3/4` fused `self_attn.qkv_proj` and `mlp.gate_up_proj` load-time row slicing (and optional bias slicing) in `oktin-core`.
  - Added `Gemma 2/3` parity on CPU (unit-offset RMSNorm pre-add, post-embedding `* sqrt(hidden)` scaling, `GeGLU`/`gelu_tanh`, `query_pre_attn_scalar`, attention/final logit softcapping, 4-norm sandwich layout) and CUDA helper kernels (`oktin_geglu_tanh_mul`, `oktin_scale_inplace_f32`, `oktin_logit_softcap_f32`).
  - Added `text_config` fallback for Gemma 3 multimodal `config.json`.
  - Wired Sparse MoE CPU execution (`CpuMoeBlock` for Mixtral `block_sparse_moe.gate` + `w1/w2/w3` and Qwen2/3-MoE `mlp.gate` + `gate_proj/up_proj/down_proj`) with `f32` router softmax, top-k, and optional renormalization.
- **Header-only `oktin inspect <model> [--json] [--ctx N]`:** New `inspect_model_headers()` in `oktin-loader` reads only `config.json` and SafeTensors JSON headers (zero weight payload mmap), tolerates unsupported dtypes (`F8_E4M3`, `F8_E5M2`, `I32`, `BOOL`) and 0-D scalars, detects AWQ/GPTQ/FP8/vision/`auto_map`/missing `tokenizer.json`, and estimates RAM/VRAM across all tiers (`q2`–`bf16`). Live verified on `qwen2.5-coder-1.5b` (`782.3 MiB` estimated vs `782.31 MiB` actual).
- **Streaming memory accounting & `docs/MEMORY_MODEL.md`:** Added reusable `Q4UploadStaging` + `quantize_bf16_to_q4_g64_into`, `process_rss_mb()` / `peak_process_rss_mb()` (`VmHWM:` on Linux), `Method::MemoryStats`, additive `weights_mb`/`kv_cache_mb`/`scratch_mb`/`peak_rss_mb` fields on `RunReceipt`, and 6 additive memory fields (`load_ms`, `weights_mb`, `kv_cache_mb`, `scratch_mb`, `peak_rss_mb`, `vram_mb`) on `oktin bench --json`.
- **Bot/pipe CLI ergonomics & static `musl` CI:** Added `-q`/`--quiet`, `--json-stream` (NDJSON events per line), and `--system <prompt>` to `oktin run` and piped stdin mode (`echo "..." | oktin -q`); routed leading-dash piped flags to `cmd_default` with full `read_to_string`; added `x86_64-unknown-linux-musl` & `aarch64-unknown-linux-musl` release builds and `armv7`/`riscv64` cross-checks in `.github/workflows/ci-matrix.yml` and `release-assets.yml`.
- **Pure-engine structured token-stream parsing (`oktin-protocol::structured`, `oktin-edge`, `--json-stream`):** Zero-dependency stateful `StructuredStreamParser` separates `<think>...</think>` into `reasoning_content` (OpenAI SSE/JSON), `thinking_delta` (Anthropic SSE), or `{"event":"reasoning"}` (`--json-stream`), and parses `<tool_call>...</tool_call>` / Mistral `[TOOL_CALLS][...]` into OpenAI `tool_calls` (setting `finish_reason: "tool_calls"`) — strictly wire-format parsing only, **zero tool execution and zero agent loop**.
- **Verified local benchmarks (`RTX 3050 Laptop GPU` 4 GiB, Q4, 3-run median):** `qwen2.5-coder-1.5b` `load_ms` **`240.99 ms`**, `p50 TTFT` **`35.43 ms`**, decode **`170.91 tok/s`** (`170.40 avg`), `weights_mb` **`782.31 MiB`**, `kv_cache_mb` **`21.88 MiB`**, `scratch_mb` **`0.69 MiB`**, `peak_rss_mb` **`1,071 MiB`**, `vram_mb` **`804 MiB`**, `76.0 °C CPU / 73.2 °C GPU`.
- **Release binaries:** `oktin` **1,249,824 B** (`1.192 MiB`, CPU-only, gate `<= 1.40 MiB`) / **1,680,936 B** (`1.603 MiB`, CUDA+NVRTC, gate `<= 1.80 MiB`), `oktin-edge` **503,112 B** (`0.480 MiB`).
- **GPU Multimodal & Bidirectional Encoders:** CUDA `embed`/`rerank`/`classify` + bidirectional attention and post-LN encoders (`BERT`/`RoBERTa`/`XLM-R`/`BGE-M3`).
- **Hybrid Linear Attention (`Qwen3.5` / Gated DeltaNet):** `CpuLinearAttn` (`O(1)` state, `in_proj_a`/`in_proj_b`, metadata-driven `head_dim`, snapshot/restore, ZDR zeroize) + CUDA `oktin_causal_conv1d_silu_f32` & `oktin_deltanet_recurrent_step_f32` kernels with live RTX 3050 parity (`<= 5.96e-8`).
- **Memory & Smart Host/I/O:** Fast-TurboQuant FWHT rotated `i8` KV (zero-alloc stack buffers + ZDR zeroize), `MoeExpertCache` + live `TrimLevel` propagation, `--memory-guard <safe|balanced|aggressive|NG>`, `Affine4`/`Affine8` in `oktin-kv`, aligned `read_neuron_bundle` (`pread`/`seek_read`), and per-package release profile (`opt-level = "z"` default, `opt-level = 3` for compute crates).
- **Ternary, Audio & Vision:** Pure-Rust `BitNet b1.58` ternary weights (`HostWeight::Ternary158`), `WhisperEncoderLayer`/`WhisperDecoderLayer` (`Method::Transcribe` + `/v1/audio/transcriptions`), `VisionProjector`, `generate_stream_with_prefix`, and zero-dependency **RFC 1951 DEFLATE PNG decoder** (`BTYPE=00/01/10`, filters 0–4, CRC32/Adler-32).
- **`oktin-edge` Parity & Runtime Profiles:** `GET /v1/models/{id}`, `POST /v1/completions`, `POST /v1/responses`, daemon-backed `POST /tokenize` & `POST /detokenize`, `stream_options.include_usage`, `return_progress`, `tool_choice`/`parallel_tool_calls`, SSE `: keep-alive`, non-loopback API key guard, `JsonSchemaSubset` validator, and `ModelProfileRegistry` (`Method::ProfileSet`/`ProfileList` + `profiles.conf`).
- **ROCm Diagnostics & Packaging:** Windows HIP SDK (`HIP_PATH`, `lib.exe`/`llvm-ar.exe`) & RDNA 1–4 support in `crates/oktin-rocm/build.rs`, `RocmPreflight::parse_rocminfo` ISA overwrite fix (#56), explicit `rocm_dispatch_unwired` warning, honest `parity` label, HIP-visible device reporting in `doctor --json` (#49), root Podman/Docker `Containerfile`, `oktin-ffi` headers packaged in `release-assets.yml`, Dual CUDA track notes (`13.x` vs `12.9.x`), reproducible builds (`--locked` + `SOURCE_DATE_EPOCH`), and standardized **Apache License 2.0** (`LICENSE` + `NOTICE`).
- **Local `--zdr-mode strict` boundary:** prevents disk KV spill, `runs.jsonl` receipts, and cross-request prefix cache reuse, and zeroizes transient buffers; it cannot prevent OS swap/kernel-level memory inspection on a compromised host.
- **Verified live E2E & bench (`>= 1.5B`, RTX 3050 Laptop 4 GiB, 512 tok):** `qwen3-1.7b` CUDA `142.97 tok/s` median (`142.38 avg`, `39.6 ms` avg TTFT, `466 MiB` peak RSS, `1145 MiB` VRAM, `77.0 °C` GPU); CPU Q4 `15.46 tok/s` (`402.55 ms` TTFT, `1205 MiB` peak RSS); `embed` (`norm=1.000000`, `cos_rel=0.856949 > cos_irr=0.855682`), `rerank` (`0.963230 > 0.926343`), `qwen3-4b` CUDA hybrid `run`, `qwen3-1.7b` CPU `--quant q4 --kv-quant turbo --memory-guard safe` (`1089 MiB RAM`).

### Fixed

- **`MADV_DONTNEED` page-alignment bug (`oktin-loader`):** Aligned `start` up and `end` down to `4096 B` pages in `apply_mmap_advice` so Linux `madvise(MADV_DONTNEED)` no longer silently fails with `EINVAL` on unaligned SafeTensors tensor offsets.
- **CUDA BF16 prefill stream ordering (`mini_blas_gemm.cu`):** Passed explicit `stream` to `oktin_mini_blas_bf16_prefill_gemm` (fixing default stream `0` ordering), replaced unconditional `<cuda_bf16.h>` in `mini_blas_gemm.cu` with `mini_bf16_t` for `sm_61+` portability, removed unused `DP4A_BK`, hardened `oktin_f32_to_bf16` NaN/Inf handling, guarded `oktin_cuda_l2_reset_window` on pre-Ampere GPUs, and added 48 KiB opt-in SMEM fallback in `oktin_residual_add_rmsnorm_q8` for Pascal.
- **`ModelArch::Mixtral` misclassification:** Fixed `"mixtral"` mapping to `ModelArch::Mistral` (`is_moe: false`) -> `ModelArch::Mixtral` (`is_moe: true`); updated `DaemonState::detect_arch` to prefer `config.json` `model_type` over filename heuristics.
- **Cross-arch `armv7` / `riscv64` compiler warnings:** Gated `x86_64`-only SIMD feature checks and `PreparedInput` SIMD fields with clean `#[cfg]` attributes (zero new `#[allow]` pragmas).
- **Live `load_ms` & clean piped `BrokenPipe` handling (`oktin-daemon`):** Recorded real cold-load latency in `DaemonState::load_ms` (both CPU & CUDA paths) so `oktin bench --json` and `RunReceipt` report true `load_ms`; handled `io::ErrorKind::BrokenPipe` gracefully when piped into `head` or consumers that close stdout early (`EXIT=0`, zero panic).
- **Honesty note:** Multi-GPU layer-split, Pascal `sm_61`, Turing `TU116/117`, non-NVIDIA backends (Vulkan 1.3, ROCm/HIP, Metal), and physical ARM64 remain *CI/unit-tested, awaiting physical hardware receipts*. Note that models such as Qwen4 or Muse-Glimmer-1.5 are not yet hardware-validated; structured token-stream parsing only separates reasoning/tool-call envelopes and does not execute tools or run an agent loop.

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
