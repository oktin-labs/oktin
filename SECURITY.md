# Security Policy

Report vulnerabilities privately via GitHub Security Advisories (do **not** open a public issue). Include reproduction steps, affected crate(s)/version, and impact.

## Guarantees

- **Local-only IPC:** `0600` Unix Domain Socket on Unix (no open TCP ports by default); constant-time `AUTH` token loopback on Windows.
- **Parser hardening:** Checked bounds/offsets on SafeTensors and `.oktin` lazy-open; opt-in `--verify-cache` (`OKTIN_VERIFY_CACHE=1`) full FNV-1a checksum; zero pickle execution.
- **Stateless telemetry:** `runs.jsonl` stores timings/counters only — zero prompt or response text.
- **Gateway guards:** `oktin-edge` enforces a 16 MiB body cap (`HTTP 413`), Bearer auth (`--no-auth-loopback` for localhost only), rate limiting, localhost-only `/metrics`, and SSE cancel watchers.
- **Supply chain:** `cargo audit --deny warnings`, `cargo deny --all-features check`, and `fuzz/` targets.
