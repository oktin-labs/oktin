# Contributing to Oktin

Thank you for helping make local LLM inference faster, lighter, and more portable.

## Clean-Room Policy

Oktin is built from scratch in Rust without wrapping `llama.cpp`, Ollama, or vLLM.
- Do not copy source code verbatim from GPL/AGPL or external runtimes.
- Keep all UI, CLI, error messages, and documentation in clear, plain English.
- Every performance claim must be reproducible and backed by real measurements on real hardware.

## Local Verification Gate

Before opening a pull request, make sure all checks pass locally:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo audit --deny warnings
cargo deny check
```

If you are working on an optional GPU backend enabled on your system, also run its feature-gated clippy and parity tests before submitting a PR.

## Areas Looking for Contributors

- **macOS / Apple Silicon (Metal & Unified Memory)** — validate and wire the experimental `backends/metal/q4_gemv.metal` shader and unified-memory KV cache.
- **Windows (MSVC & ARM64)** — validate native packaging, `nvcc.exe` CUDA builds, and `GlobalMemoryStatusEx` / EcoQoS behavior.
- **AMD / Intel (ROCm / Vulkan)** — compile and benchmark `backends/vulkan/*.comp` (FP64-free) and `backends/rocm/q4_gemv.hip` via `tools/verify/`.
- **Model Architectures** — Qwen3 (QK-norm / MoE), Gemma 3, Phi-4-mini, and Mistral.
- **Quantization & Performance** — tuned `Q4_G32` / `Q8_0` kernels and graph-captured speculative verification.
