# Security Policy

**In plain English:** Oktin is built to stay on your own computer, refuse unsafe files, verify downloads before installing them, and never leak your prompts. If you find a security issue, please report it privately via GitHub Security Advisories — do **not** open a public issue. Include steps to reproduce, the affected crate/version, and impact.

## Security Guarantees

- **Private local connection only:** Sockets resolve in order `OKTIN_SOCKET` → `$XDG_RUNTIME_DIR/oktin/oktin.sock` (`0700` dir) → private per-UID `$TMPDIR/oktin-<uid>/oktin.sock` (no hardcoded `/tmp/oktin.sock`). `IpcServer::bind_at` rejects symlinks, wrong owner UIDs, and permissive modes (`mode & 0o077 == 0`) for `oktin`/`oktin-*` and newly created folders; sockets bind `0600`. Windows uses constant-time `AUTH` token loopback.
- **Safe model file reading:** Checked bounds/offsets on `SafeTensors` and `.oktin` lazy-open, sharded path-traversal blocking, 100 MiB header cap, atomic `.kv` writes with overflow guards, opt-in `--verify-cache` (`OKTIN_VERIFY_CACHE=1`) full FNV-1a checksum, and zero pickle execution.
- **Zero-prompt logs & telemetry:** `runs.jsonl` stores timings/counters only (zero prompt/reply text, `0600`, no `/tmp` fallback, opt-in only under `--zdr-mode standard --allow-runs-log`). Structured logs (`oktin_log!`) strip newlines/control chars and escape `< 0x20` in `escape_json`.
- **Gateway & C-ABI protections:** `oktin-edge` enforces a connection cap (`--max-connections`, default `256`, `HTTP 503`), 16 MiB body cap (`413`), header count/size limits (`431`), duplicate/invalid `Content-Length` blocking (`400`), `Transfer-Encoding` rejection (`501`), cross-origin `Origin:` CSRF blocking (`403`) in `--no-auth-loopback` mode, Bearer auth, rate limiting, localhost-only `/metrics`, SSE cancel watchers, and `502`/SSE error propagation. All `oktin-ffi` `extern "C"` functions use `catch_unwind`, null/UTF-8 checks, and RAII `ActiveCancelGuard`.
- **Safe installers & supply chain:** `install.sh` and `install.ps1` fail closed when `SHA256SUMS.txt` is missing, mismatched, or unverifiable (override only via explicit `--allow-unverified` / `-AllowUnverified`) and pass `--locked` on source builds. Releases publish deterministic CycloneDX 1.5 SBOMs, `SHA256SUMS.txt`, and SLSA provenance attestations (`actions/attest-build-provenance@v2`). CI enforces least-privilege `permissions:`, `cargo audit --deny warnings`, `cargo deny --all-features check`, and `fuzz/` targets.

## Lockfile Review Policy

- Direct dependencies are pinned intentionally in workspace and crate `Cargo.toml` files.
- `Cargo.lock` diffs are reviewed as code during pull request review.
- `cargo update` is run intentionally as its own change — never as an incidental PR side effect.
- CI and release workflows enforce `--locked` on `cargo clippy`, `cargo test`, `cargo build`, and `cargo check` so dependencies cannot drift silently.
