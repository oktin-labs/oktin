# Contributing to Oktin

We welcome anyone who wants to make Oktin faster, safer, clearer, or easier to use — whether you are fixing a typo, testing on your laptop, submitting a benchmark receipt, or writing GPU kernels.

Oktin stays focused on one job: a **headless LLM inference engine** (Rust runtime + native GPU kernels).

## Ground Rules

- Do **not** add TUI, web UI, chat history, prompt presets, or agent/tool loops to this repository.
- Do **not** wrap `llama.cpp`, Ollama, vLLM, or copy GPL/AGPL code.
- Keep CLI output, errors, and docs in clear, concise English.
- Keep dependencies strictly one-way (higher tiers may only depend on lower tiers), enforced by `crates/oktin-engine/tests/workspace_dag.rs`.

## Checks to Run Before Opening a PR

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo deny --all-features check
cargo audit --deny warnings
```

## Lockfile Review Policy

- Direct dependencies are pinned intentionally.
- Review `Cargo.lock` diffs as code.
- Run `cargo update` intentionally — never as an incidental PR side effect.
- CI enforces `--locked` on build, check, clippy, and test commands.

## Branching

- Always start feature/fix branches from the latest `upstream/dev` (never `main`) to avoid merge conflicts.
- Target feature/fix PRs to `oktin-labs/oktin:dev`.
- `main` accepts release PRs from `dev`, `release/*`, or `hotfix/*` only (enforced by `.github/workflows/pr-target-guard.yml`).

## Hardware Testing & Standardized Benchmark Receipts

If you are testing Oktin on AMD (ROCm/Vulkan), Apple Silicon (Metal), Intel Arc (Vulkan), or ARM64 SBCs, please generate a sanitized receipt so results stay comparable across machines:

```bash
oktin doctor --reprobe --json
./scripts/verify_hardware.sh --model <model> --runs 3
```

- **Multi-GPU AMD ROCm hosts:** set `HIP_VISIBLE_DEVICES=<idx>` to select a specific card (the HIP runtime respects it; `rocminfo` does not). For per-architecture builds from source, pass `OKTIN_ROCM_ARCH=gfxXXXX` (e.g., `gfx1100`, `gfx1101`, `gfx1201`).
- Submit results using the **Benchmark Receipt** or **Hardware Report** GitHub issue templates. The script strips `$USER`, `$HOME` paths, and hostnames and never records prompt text.

## License

All contributions are dual-licensed under **Apache-2.0 OR MIT**.
