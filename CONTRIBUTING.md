# Contributing to Oktin

**In plain English:** We welcome anyone who wants to make Oktin faster, safer, clearer, or easier to use — whether you are fixing a typo, testing on your laptop, submitting a benchmark receipt, or writing GPU kernels.

Oktin stays focused on one job: a **headless LLM inference engine** (Rust runtime + native GPU kernels).

## Ground Rules

- Do **not** add TUI, web UI, chat history, prompt presets, or agent/tool loops to this repository.
- Do **not** wrap `llama.cpp`, Ollama, vLLM, or copy GPL/AGPL code.
- Keep CLI output, errors, and docs in clear, plain English.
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

- Target feature/fix PRs to `oktin-labs/oktin:dev`.
- `main` accepts release PRs from `dev`, `release/*`, or `hotfix/*` only (enforced by `.github/workflows/pr-target-guard.yml`).

## License

All contributions are dual-licensed under **Apache-2.0 OR MIT**.
