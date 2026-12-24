# Contributing

Oktin is a **100% pure, headless LLM inference engine** in Rust.

## Rules

- Do **not** add TUI, web UI, chat history, prompt presets, or agent/tool-loop logic to this workspace.
- Do **not** wrap `llama.cpp`, Ollama, vLLM, or copy GPL/AGPL code.
- Keep CLI output, errors, and docs in plain English.
- Keep dependencies strictly monotonic (`Level N -> Level < N`), enforced by `crates/oktin-engine/tests/workspace_dag.rs`.

## Checks

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny --all-features check
cargo audit --deny warnings
```

## Branching

- Target feature/fix PRs to `oktin-labs/oktin:dev`.
- `main` accepts release PRs from `dev` only.

## License

All contributions are dual-licensed under **MIT OR Apache-2.0**.
