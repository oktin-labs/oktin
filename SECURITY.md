# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.
Report vulnerabilities privately via GitHub Security Advisories on this repository with:
- Steps to reproduce or a minimal proof of concept
- Affected crate(s) and Oktin version
- Impact assessment (for example: memory safety, parser DoS, or IPC permission bypass)

## Built-In Security Guarantees

- **Local-only IPC:** On Unix, the `oktin` daemon listens exclusively on a Unix Domain Socket (`0600` permissions, zero open TCP ports by default). On Windows, it binds to `127.0.0.1:0` with a per-session `AUTH` bearer token validated in constant time with a 2-second read timeout and bounded line length.
- **SafeTensors / `.oktin` parser hardening:** Checked offset arithmetic, header length bounds, FNV-1a cache checksums, and zero pickle/arbitrary code execution.
- **Gateway DoS protection:** `oktin-edge` enforces a 16 MiB request body cap (`HTTP 413`), Bearer token authentication (with explicit opt-in `--no-auth-loopback` restricted to `127.0.0.1` / `::1`), per-tenant token-bucket rate limiting, localhost-only `GET /metrics`, and SSE disconnect cancellation watchers on both `/v1/chat/completions` and `/v1/messages`.
- **Supply-chain gates:** Verified in CI with `cargo audit --deny warnings`, `cargo deny check`, and weekly `cargo-fuzz` smoke checks under `fuzz/`.
