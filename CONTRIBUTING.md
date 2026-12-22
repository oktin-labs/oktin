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

## Branching & Fork Workflow

Oktin keeps `oktin-labs/oktin` protected by using a **two-branch fork model**:

- **`main`** — stable, release-ready code. Protected: requires PR + CI green + code-owner review, squash-merge only, no force-push or direct commits.
- **`dev`** — active integration branch. All feature/fix PRs from forks target `dev` first.
- **Releases** — promote `dev` → `main` via a release PR once all matrix checks and benchmarks pass, then tag `vX.Y.Z`.

### Local Remote Setup (Fork)
```bash
git remote add upstream https://github.com/oktin-labs/oktin.git
git remote set-url origin https://github.com/<your-username>/oktin.git
git fetch --all --prune
```
Create feature branches from `upstream/dev`, open PRs against `oktin-labs/oktin:dev`, and report security vulnerabilities privately per [`SECURITY.md`](SECURITY.md).

## Areas Looking for Contributors

- **macOS / Apple Silicon (Metal & Unified Memory)** — benchmark and expand `crates/oktin-metal` (`--features metal`) and `backends/metal/q4_gemv.metal`.
- **Windows (MSVC & ARM64)** — validate native packaging, `nvcc.exe` CUDA builds, and `GlobalMemoryStatusEx` / EcoQoS behavior.
- **AMD / Intel (ROCm / Vulkan)** — benchmark `crates/oktin-rocm` (`--features rocm`) and `crates/oktin-vulkan` (`--features vulkan`).
- **Model Architectures** — Qwen3 (MoE), Gemma 3, Phi-4-mini, and Mistral.
- **Quantization & Performance** — tuned `Q4_G32` / `Q8_0` kernels, `imatrix`/QuaRot integration, and graph-captured speculative verification.
