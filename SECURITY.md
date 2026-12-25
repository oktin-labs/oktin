# Security Policy

Report vulnerabilities privately via GitHub Security Advisories (do **not** open a public issue). Include reproduction steps, affected crate(s)/version, and impact.

## Guarantees

- **Local-only IPC:** `0600` Unix Domain Socket on Unix (no open TCP ports by default); constant-time `AUTH` token loopback on Windows.
- **Parser hardening:** Checked bounds/offsets on SafeTensors and `.oktin` lazy-open, sharded SafeTensors path-traversal blocking + 100 MiB header cap, atomic `.kv` writes with overflow guards, opt-in `--verify-cache` (`OKTIN_VERIFY_CACHE=1`) full FNV-1a checksum, and zero pickle execution.
- **Stateless telemetry:** `runs.jsonl` stores timings/counters only — zero prompt or response text.
- **Gateway & FFI guards:** `oktin-edge` enforces a 16 MiB body cap (`HTTP 413`), header count/size limits (`HTTP 431`), Bearer auth (`--no-auth-loopback` for localhost only), rate limiting, localhost-only `/metrics`, SSE cancel watchers, `502`/SSE error propagation, and per-request sampling isolation. All `oktin-ffi` `extern "C"` entrypoints are wrapped in `catch_unwind` with null/UTF-8 validation.
- **Supply chain:** `cargo audit --deny warnings`, `cargo deny --all-features check`, and `fuzz/` targets.
