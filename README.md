<p>
  <img src="assets/oktin-banner.svg" width="100%" alt="Oktin — Pure Rust LLM Inference Engine" />
</p>

# Oktin

**A simple, fast LLM engine written in Rust.**

No chat UI. No agent bloat. No Python. No Docker. No wrappers.

Oktin does one job well: load a model and generate text. It reads Hugging Face `SafeTensors` models directly (or `.oktin` cache files) and runs on your laptop, desktop, or server as:
- a **1.5 MB** command-line binary (`oktin`, `1.2 MB` CPU-only),
- a **Rust library** (`oktin-engine`),
- a **C library** (`oktin-ffi`) for Python, Go, Node, Swift, or C#, or
- a local **OpenAI/Anthropic-compatible API** (`oktin-edge`).

Use whatever client or UI you like (OpenCode, Claude Code, or your own app) on top of Oktin.

<p>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.101%2B-black?style=flat-square" alt="Rust" height="20" /></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-black?style=flat-square" alt="License" height="20" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/cargo--audit-0%20vulns-black?style=flat-square" alt="Security Audit" height="20" /></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/Dependencies-30%20crates-black?style=flat-square" alt="Dependencies" height="20" /></a>
  <a href="https://github.com/sponsors/oktin-labs"><img src="https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-black?style=flat-square" alt="Sponsor" height="20" /></a>
</p>

---

## Why Oktin

- **Small & simple:** Only 30 dependencies and a **1.5 MB** binary (`1.2 MB` CPU-only). No UI or chat state inside the engine.
- **No conversion step:** Loads Hugging Face `SafeTensors` directly, with an optional `.oktin` cache for faster restarts (`--verify-cache` to check integrity).
- **Saves memory automatically:** Supports 2-bit to 8-bit weights and compressed KV cache (`k8v4`, `q8`, `turbo`) that adapts to your available RAM/VRAM.
- **Safe by default:** Listens on a private local Unix socket (`0600`) with no open network ports. Run logs (`runs.jsonl`) never save your prompts or replies.
- **Free & open source:** Dual-licensed under **`MIT OR Apache-2.0`**. Use it, change it, or build anything on top of it — even commercially.

*The engine runtime is pure Rust. GPU kernels use native GPU languages (`CUDA`, `HIP`, `Metal`, `Vulkan`).*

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
oktin zdr --check --json               # audit Zero Data Retention posture
oktin bench --model qwen2.5-coder-1.5b --device gpu --runs 3 --json
oktin pull Qwen/Qwen2.5-3B-Instruct    # pull SafeTensors from Hugging Face
oktin run Qwen/Qwen2.5-3B-Instruct "Explain Rust ownership."
echo "Explain Rust ownership." | oktin # pipe stdin directly
oktin runs --limit 20                  # stateless run telemetry (opt-in)
oktin help serve                       # per-command --help
```

Other commands: `serve`/`up`, `list`/`ls`, `ps`, `show`, `stop`/`unload`, `rm [--cache]`, `trim`, `mode <auto|shared|dedicated>`, `tune`, `eval-kl`, `calibrate`, `launch`, `status`, `health`, `monitor`/`top`, `metrics`, `cache`, `schema`.

**Zero Data Retention (ZDR) by default:** Oktin defaults to `--zdr-mode strict` (zero `.kv` disk spill, zero `runs.jsonl` writes, zero cross-request prefix reuse, volatile host buffer zeroization). Set `OKTIN_OFFLINE=1` to block all outbound pulls.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/ZDR_POLICY.md`](docs/ZDR_POLICY.md), [`docs/EMBEDDER_GUIDE.md`](docs/EMBEDDER_GUIDE.md), and [`examples/wrappers/`](examples/wrappers/).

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
    .kv_quant(KvMode::K8V4)
    .build()?;

let receipt = engine.generate_text("Explain Rust ownership.", &GenerateParams::default(), Arc::new(AtomicBool::new(false)), |event| {
    // TokenEvent::Delta | Done | Cancelled | Error
})?;
```

C-ABI (`cdylib` + `staticlib` + [`include/oktin.h`](crates/oktin-ffi/include/oktin.h)):

```bash
cargo build --release -p oktin-ffi
```

Symbols: `oktin_abi_version`, `oktin_engine_load`, `oktin_engine_generate`, `oktin_engine_generate_text`, `oktin_engine_cancel`, `oktin_engine_trim`, `oktin_engine_stats_json`, `oktin_engine_free`.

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
| **Vulkan 1.3** | `oktin-vulkan` | Implemented, compiled (`--features vulkan`), all 18 FP64-free SPIR-V shaders validated (`glslangValidator`), live Vulkan 1.3 parity tested (`RTX 3050`) |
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
