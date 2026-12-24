<p>
  <img src="assets/oktin-banner.svg" width="100%" alt="Oktin — Pure Rust LLM Inference Engine" />
</p>

# Oktin

**A 100% pure, headless LLM inference engine written in Rust.**

No TUI. No chat history. No agent loops. No Python. No Docker. No `llama.cpp`, `ggml`, or Ollama wrappers.

Oktin loads Hugging Face `SafeTensors` and native `.oktin` caches directly via zero-copy `mmap` and turns `(tokens, sampling_params, cache_key)` into `(tokens, logits, timings, telemetry)` — as a **2.1 MB** headless binary, an embeddable Rust crate (`oktin-engine`), a stable C-ABI (`oktin-ffi`), or a decoupled OpenAI/Anthropic HTTP gateway (`oktin-edge`).

Clients (OpenCode, Claude Code, custom apps, web UIs) own conversations, prompt templates, and tool loops. Oktin owns inference.

<p>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.85%2B-black?style=flat-square" alt="Rust" height="20" /></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-black?style=flat-square" alt="License" height="20" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/cargo--audit-0%20vulns-black?style=flat-square" alt="Security Audit" height="20" /></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/Dependencies-30%20crates-black?style=flat-square" alt="Dependencies" height="20" /></a>
</p>

---

## Key Properties

- **Pure Engine, Zero Bloat:** 30 crate dependencies, **2.1 MB** release binary, no UI or session logic.
- **Direct Loading & Quantization:** Zero-copy `SafeTensors` / lazy-open `.oktin` v2 (`--verify-cache` opt-in), `Q2_I64`–`Q8_G64` ladder, QuaRot rotation, and optional `quant-e8p` 2-bit lattice.
- **Universal Runtime & Fallbacks:** `OktinDeviceProfile` v2 (`io_uring_disabled` value check, `cgroup v2/v1` limits, CPU micro-probe cache), 10 deterministic fallback ladders (`TrimLevel L0–L4`, error/`NaN`/thermal step-down), and a 18-op `ComputeBackend` Parity Oracle.
- **Local-First Security:** `0600` Unix Domain Socket on Unix (zero open TCP ports by default), authenticated loopback on Windows, and stateless `runs.jsonl` receipts (zero prompt/response text).
- **100% Free & Open Source:** Dual-licensed under **`MIT OR Apache-2.0`** — zero copyleft.

*Device kernels use vendor-native languages (`.cu`, `.hip`, `.metal`, `.comp`/SPIR-V); runtime, loader, scheduler, tokenizer, IPC, SDK, and HTTP gateway are pure Rust.*

---

## Quick Start

### Install

```bash
# Linux (x86_64 / ARM64) & macOS
curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash
```

```powershell
# Windows (x86_64 & ARM64 PowerShell)
irm https://raw.githubusercontent.com/oktin-labs/oktin/main/install.ps1 | iex
```

Or build locally with `./install.sh` (`--cpu` or `--cuda` to override auto-detection).

### CLI

```bash
oktin doctor --reprobe                 # hardware profile + CPU bandwidth probe
oktin parity --all-backends            # 18-op canonical Parity Oracle check
oktin pull Qwen/Qwen2.5-3B-Instruct    # pull SafeTensors from Hugging Face
oktin run Qwen/Qwen2.5-3B-Instruct "Explain Rust ownership."
echo "Explain Rust ownership." | oktin # pipe stdin directly
oktin runs --limit 20                  # stateless run telemetry (runs.jsonl)
oktin help serve                       # per-command --help
```

Other commands: `serve`/`up`, `list`/`ls`, `ps`, `show`, `stop`/`unload`, `rm [--cache]`, `trim`, `mode <auto|shared|dedicated>`, `tune`, `eval-kl`, `calibrate`, `launch`, `status`.

### HTTP Gateway (`oktin-edge`)

```bash
oktin serve --model qwen2.5-3b-instruct --device auto --quant q4
oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback
```

Routes: `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/messages/count_tokens`, `POST /v1/mode`, `POST /v1/trim`, `GET /health`, `GET /metrics` (localhost-only).

---

## Embed in Rust & C-ABI

```rust
use oktin_engine::{DevicePolicy, EngineGovernorMode, GenerateParams, KvMode, OktinEngine};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

let engine = OktinEngine::builder()
    .model_path("~/.local/share/oktin/models/qwen2.5-3b-instruct")
    .device(DevicePolicy::Auto)
    .governor(EngineGovernorMode::Auto)
    .kv_quant(KvMode::Auto)
    .build()?;

let receipt = engine.generate(&prompt_tokens, &GenerateParams::default(), Arc::new(AtomicBool::new(false)), |event| {
    // TokenEvent::Delta | Done | Cancelled | Error
})?;
```

C-ABI (`cdylib` + `staticlib` + [`include/oktin.h`](crates/oktin-ffi/include/oktin.h)):

```bash
cargo build --release -p oktin-ffi
```

Symbols: `oktin_abi_version`, `oktin_engine_load`, `oktin_engine_generate`, `oktin_engine_cancel`, `oktin_engine_trim`, `oktin_engine_stats_json`, `oktin_engine_free`.

---

## Architecture

Enforced as a strict monotonic DAG by [`crates/oktin-engine/tests/workspace_dag.rs`](crates/oktin-engine/tests/workspace_dag.rs):

| Layer | Crates | Role |
| :--- | :--- | :--- |
| **0 — Foundations** | `oktin-protocol`, `oktin-hw`, `oktin-quant`, `oktin-kv` | DTOs (`KvMode`, `TrimLevel`, `RunReceipt`), capability graph + micro-probe + fallback ladders, quant math, paged Radix KV |
| **1 — Data & Contract** | `oktin-loader`, `oktin-tokenizer`, `oktin-backend` | Lazy-open `.oktin` v2 / SafeTensors `mmap`, pure BPE tokenizer, 18-op `ComputeBackend` trait & Parity Oracle |
| **2 — Backends** | `oktin-core` (CPU), `oktin-cuda`, `oktin-rocm`, `oktin-metal`, `oktin-vulkan` | SIMD CPU engine, modular CUDA (+ `nvrtc` probe), ROCm/HIP, Metal, FP64-free Vulkan 1.3 |
| **3 — Orchestration** | `oktin-scheduler`, `oktin-engine` | RAII `BatchScheduler`, stage-specific Hybrid DP + multi-GPU slicer, Rust SDK |
| **4 — Surfaces** | `oktin-ipc`, `oktin-daemon`, `oktin-ffi`, `sidecars/oktin-edge` | `0600` UDS / loopback IPC, `oktin` CLI/daemon (`cli/` modules), C-ABI, OpenAI/Anthropic gateway |

### Backend Validation Status

| Backend | Crate | Status |
| :--- | :--- | :--- |
| **CPU (SIMD + scalar)** | `oktin-core` | Implemented, tested, **hardware-validated** (`x86_64` AVX-512/AVX2) |
| **NVIDIA CUDA** | `oktin-cuda` | Implemented, tested, **hardware-validated** (`RTX 3050`, `Q4_G64`, `k8v4`) |
| **Vulkan 1.3** | `oktin-vulkan` | Implemented, compiled (`--features vulkan`), Parity Oracle tested; full 18-op SPIR-V shaders pending |
| **AMD ROCm / HIP** | `oktin-rocm` | Implemented, compiled, Parity Oracle tested; awaiting physical AMD GPU run |
| **Apple Metal** | `oktin-metal` | Implemented, CI-compiled (`macos-latest`), Parity Oracle tested; awaiting Apple Silicon run |

---

## Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny --all-features check
cargo audit --deny warnings
oktin parity --all-backends
```

---

## License

Dual-licensed under **[MIT](LICENSE-MIT)** or **[Apache-2.0](LICENSE-APACHE)**. Free to use, modify, embed, and build anything on top of Oktin for personal, academic, or commercial purposes with zero copyleft obligations.

- [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`CHANGELOG.md`](CHANGELOG.md)
