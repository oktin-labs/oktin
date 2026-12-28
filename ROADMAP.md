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
| AMD ROCm / HIP | **Partial hardware receipt** | Dual-GPU device detection verified (`R9700 gfx1201` + `RX 7800 XT gfx1101`, ROCm 7.2.4, PR #49); full inference & Windows HIP SDK pending |
| Apple Silicon Metal | **CI-checked** | Awaiting hardware receipts |
| Vulkan 1.3 | **CI-checked** | Awaiting hardware receipts |
| CPU (`aarch64` NEON/dotprod) | **CI-checked** | Awaiting physical ARM64/SBC receipts |

## `v0.1.4` Execution Milestones

1. **Fase 0 — Hardening & Hygiene (in progress):** Merge deep-scan hardening across core, CUDA, daemon, IPC, loader, scheduler, tokenizer, and `oktin-edge`; update release tag defaults, `CONTRIBUTING.md`, and this roadmap.
2. **Fase 1 — GPU Multimodal Core & Bidirectional Encoders:** Implement `embed`, `rerank`, and `classify` on `ResidentCudaEngine`; add bidirectional (`causal = false`) attention and encoder loaders (`BERT`, `RoBERTa`, `XLM-R`, `BGE-M3`).
3. **Fase 2 — Hybrid Linear Attention (`Qwen3.5` / Gated DeltaNet):** Wire `linear_attn.rs` into CPU and CUDA forward passes with $O(1)$ constant state, ZDR zeroization, GDN state sidecar for prefix cache reuse, and startup kernel load self-checks.
4. **Fase 3 — Memory, Smart Host/I/O Awareness & Zero-OOM Runtime:** Wire `kv_turbo` (FWHT), `moe_cache`, and `flash_stream` SSD/flash layer streaming; add `--memory-guard` tiers and evaluate signed `Affine4`/`Affine8` KV cache.
5. **Fase 4 — Pure-Rust `bitnet_158`, Audio (Whisper) & Vision (VLM):** Complete loader and execution wiring for ternary 1.58b weights, Whisper encoder-decoder transcription, and lightweight pure-Rust vision projector support.
6. **Fase 5 — Continuous Batching, `oktin-edge` Parity & Cross-Backend Completeness:** Enable multi-sequence `MultiSeqKvPool` + `BatchScheduler` + `hybrid_dp`; add `/v1/completions`, `/v1/responses`, `/tokenize`, `/detokenize`, `GET /v1/models/{id}`, `stream_options.include_usage`, SSE keep-alive, real `context_window` reporting, `tool_choice` / `json_schema` validation, per-model aliases/TTL/pinning/profiles, `InterGpuBridge`, and Windows HIP SDK / RDNA 1 support in `oktin-rocm`.
7. **Fase 6 — Dual CUDA Tracks, CI GPU & `< 1.50 MiB` Optimization:** Separate CUDA 13.x (`sm_75–sm_120`) and legacy CUDA 12.9.x (`sm_50–sm_89`) release tracks, add CI compile checks for `--features cuda` and `--features rocm`, package `oktin-ffi`, verify `TU116` (`dp4a`/`HFMA`), add Podman guidance, document reproducible builds, and optimize binary size toward `< 1.50 MiB`.
8. **Fase 7 — Full Security Audit, Zero Dead Code & Zero Tech Debt:** Eliminate remaining dead code and misleading comments, audit all `unsafe`/FFI/CUDA/ZDR paths, enforce non-loopback API key guard in `oktin-edge`, and re-scan to `0 HIGH / 0 MEDIUM / 0 LOW`.
9. **Fase 8 — Competitive H2H Benchmark Matrix & Release:** Reproducible apple-to-apple benchmarks (`>= 1.5B` latest 2026 models across text-gen, reasoning, embed, rerank, hybrid linear, MoE, vision, audio, ternary) including prefill, decode, concurrency, long context, and partial prefix cache hit; non-regression vs prior releases and updated docs.
