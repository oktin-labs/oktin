# Oktin Roadmap

Oktin is a **pure headless Rust LLM inference engine** (CLI + `oktin-engine` SDK + `oktin-ffi` C-ABI + optional `oktin-edge` OpenAI/Anthropic gateway). No Python, no Docker requirement, no web UI, no chat history presets, and no agent loops.

## Hard Constraints (Through `v1.0`)

- **Binary size:** Target **`< 1.50 MiB`** overall (CI gates: CPU-only `<= 1.40 MiB` / `1,468,006 B`, CUDA+NVRTC single-arch `<= 1.80 MiB` / `1,887,436 B`; absolute ceiling `<= 2.0 MiB`).
- **Dependencies:** Minimal pinned `Cargo.lock`; zero unnecessary external crates.
- **Privacy & safety:** Strict ZDR by default (`--zdr-mode strict`, RAM-only), zero runtime panics on untrusted input, and honest hardware-receipt reporting.

## Backend Verification Status

| Backend | Status | Notes |
|---|---|---|
| CPU (`x86_64` AVX2/AVX-512) | **Hardware-validated** | Linux & Windows tested |
| NVIDIA CUDA / NVRTC | **Hardware-validated** | `sm_50` (Maxwell) through `sm_89` (Ada); `oktin_dp4a` portable fallback for `< sm_61` |
| AMD ROCm / HIP | **Partial hardware receipt** | Daemon `Q4_G64` dispatch (`rocm_loader.rs`), GPU banner detection, and 6-kernel live HIP `parity --all-backends` wired (#65); dual-GPU detection verified (`R9700 gfx1201` + `RX 7800 XT gfx1101`, ROCm 7.2.4, PR #49) and raw HIP kernels on `RX 9070 XT` (#53); live end-to-end daemon & Windows HIP SDK verification pending (#54) |
| Apple Silicon Metal | **CI-checked** | Awaiting hardware receipts |
| Vulkan 1.3 | **CI-checked** | Awaiting hardware receipts |
| CPU (`aarch64` NEON/dotprod) | **CI-checked** | Awaiting physical ARM64/SBC receipts |

## `v0.1.4` Execution Milestones

1. **Fase 0 — Hardening & Hygiene (done — `9acb039`):** Deep-scan hardening across core, CUDA, daemon, IPC, loader, scheduler, tokenizer, and `oktin-edge`; updated release tag defaults, `CONTRIBUTING.md`, and this roadmap.
2. **Fase 1 — GPU Multimodal Core & Bidirectional Encoders (done — `80a1d39`):** Implemented `embed`, `rerank`, and `classify` on `ResidentCudaEngine`; added bidirectional (`causal = false`) attention and post-LN encoder loaders (`BERT`, `RoBERTa`, `XLM-R`, `BGE-M3`).
3. **Fase 2 — Hybrid Linear Attention (`Qwen3.5` / Gated DeltaNet) (done — `04a860d`, `eaf8c22`):** Wired `CpuLinearAttn` (`O(1)` state, snapshot/restore, ZDR zeroize, auto-load) and CUDA startup `verify_kernels_loaded()`.
4. **Fase 3 — Memory, Smart Host/I/O Awareness & Zero-OOM Runtime (done — `0e555c9`):** Wired Fast-TurboQuant FWHT `i8` KV, `MoeExpertCache` + live `TrimLevel`, `--memory-guard` tiers, `Affine4`/`Affine8` in `oktin-kv`, and per-package release profile (`opt-level = "z"` default, `3` on compute crates).
5. **Fase 4 — Pure-Rust `bitnet_158`, Audio (Whisper) & Vision (VLM) (done — `af4b77c`):** Wired `HostWeight::Ternary158`, `WhisperModel` stem (`Method::Transcribe` + `/v1/audio/transcriptions`), `VisionProjector`, and `generate_stream_with_prefix` (streaming 16 MiB base64 decoder).
6. **Fase 5 — `oktin-edge` Parity & Cross-Backend Completeness (done — `44ed981`, `eaf8c22`):** Added `/v1/completions`, `/v1/responses`, `/tokenize`, `/detokenize`, `GET /v1/models/{id}`, SSE `: keep-alive`, `JsonSchemaSubset` validation, and Windows HIP SDK / RDNA 1 (`gfx1010`/`gfx1012`) support in `oktin-rocm`.
7. **Fase 6 — Dual CUDA Tracks, Packaging & Binary Size Optimization (done — `0e555c9`, `04a860d`, `0e04b4a`):** Added Podman/Docker `Containerfile`, `oktin-ffi` header packaging and Dual CUDA track notes in `release-assets.yml`, bringing CPU `oktin` to `1.192 MiB` (`1,249,824 B`), CUDA+NVRTC `oktin` to `1.603 MiB` (`1,680,936 B`), and `oktin-edge` to `0.480 MiB` (`503,112 B`) (`opt-level = "z"` cold crates, `opt-level = 3` hot compute crates).
8. **Fase 7 — Full Security Audit & Non-Loopback Auth Guard (done — `04a860d`, `eaf8c22`):** Enforced non-loopback API key guard in `EdgeServer::bind`, zeroized transient buffers across edge/core/daemon, and passed independent deep-scan audit (`0 HIGH`).
9. **Fase 8 — Live `>= 1.5B` E2E Verification & Docs Sync (done):** Verified `qwen3-1.7b` (CUDA `run`/`embed`/`rerank` & CPU Q4 + TurboQuant) and `qwen3-4b` (CUDA hybrid), and synced `CHANGELOG.md` and `ROADMAP.md`.
