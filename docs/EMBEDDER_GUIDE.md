# Adding Oktin to Your App (Embedder Guide)

**In plain English:** You do not have to run Oktin from a terminal window. Developers can plug Oktin directly into a desktop app, backend server, or script written in almost any language — with no heavy setup and no hidden background services.

## 4 Ways to Integrate

1. **Rust Library (`oktin-engine`):** Call Oktin straight from Rust using `OktinEngine::builder()` with `ZdrPolicy`, `KvMode`, `generate_text()`, and cooperative `Arc<AtomicBool>` cancellation.
   - *Honest `v0.1.3` note:* `OktinEngine` currently runs on the SIMD CPU backend (`DevicePolicy::Auto` / `Cpu`). Passing an explicit GPU policy (`Cuda`, `Vulkan`, `Metal`, `Rocm`) returns a clear `backend_unavailable` error instead of silently running CPU; use `oktin-daemon` for live GPU execution until direct GPU wiring lands in `v0.1.4+`.
2. **C Library (`oktin-ffi` + `include/oktin.h`):** Plug Oktin into Python (`ctypes`), Go (`cgo`), Node/Bun, Swift, Zig, or C# using `cdylib` or `staticlib`. Every `extern "C"` entrypoint uses `catch_unwind`, null/UTF-8 validation, and an RAII `ActiveCancelGuard`.
   - Exported functions (8/8 verified): `oktin_abi_version`, `oktin_engine_load`, `oktin_engine_generate`, `oktin_engine_generate_text`, `oktin_engine_cancel`, `oktin_engine_trim`, `oktin_engine_stats_json`, `oktin_engine_free`.
3. **Local Web API (`oktin-edge`):** OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) compatible server over localhost. Protects your machine with a connection cap (`--max-connections`, default `256`, `HTTP 503`), duplicate/invalid `Content-Length` blocking (`400`), `Transfer-Encoding` rejection (`501`), and cross-origin `Origin:` blocking (`403`) in `--no-auth-loopback` mode.
4. **Command Line & Socket (`oktin`):** Machine-readable `--json` outputs across `doctor`, `bench`, `zdr`, `health`, `monitor`, `metrics`, `schema`, and `runs`, over a private per-UID `0700` folder / `0600` Unix Domain Socket.

## Ready-to-Copy Examples

- `examples/wrappers/rust_embed/main.rs`
- `examples/wrappers/c_ffi/example.c`
- `examples/wrappers/python_ctypes/oktin_ctypes.py`
- `examples/wrappers/ts_sidecar/sidecar.ts`

## Versioning & License

Public CLI `--json` fields, `oktin schema`, and `oktin_abi_version` follow `SemVer`. All core crates are dual-licensed **`Apache-2.0 OR MIT`**.
