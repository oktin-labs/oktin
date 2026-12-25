# Embedder & Wrapper Guide

Oktin exposes four zero-bloat integration surfaces:

1. **Rust SDK (`oktin-engine`):** In-process `OktinEngine::builder()` with typed `ZdrPolicy`, `KvMode`, `generate_text()` convenience helper, and cooperative `Arc<AtomicBool>` cancellation.
2. **C-ABI (`oktin-ffi` + `include/oktin.h`):** `cdylib` + `staticlib` for Python (`ctypes`), Go (`cgo`), Node/Bun, Swift, Zig, and C#.
   - Exports: `oktin_abi_version`, `oktin_engine_load`, `oktin_engine_generate`, `oktin_engine_generate_text`, `oktin_engine_cancel`, `oktin_engine_trim`, `oktin_engine_stats_json`, `oktin_engine_free`.
3. **HTTP/SSE Gateway (`oktin-edge`):** OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) compatible routes over loopback.
4. **CLI / IPC (`oktin`):** Machine-readable `--json` outputs across `zdr`, `health`, `monitor`, `metrics`, `schema`, and `runs`, plus `0600` Unix Domain Socket framing.

## Starter Templates

- `examples/wrappers/rust_embed/main.rs`
- `examples/wrappers/c_ffi/example.c`
- `examples/wrappers/python_ctypes/oktin_ctypes.py`
- `examples/wrappers/ts_sidecar/sidecar.ts`

## Versioning

Public CLI `--json` fields, `oktin schema`, and `oktin_abi_version` follow `SemVer`. Core crates are dual-licensed **`MIT OR Apache-2.0`**.
