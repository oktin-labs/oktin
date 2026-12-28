<p>
  <img src="assets/oktin-banner.svg" width="100%" alt="Oktin — Headless LLM Inference Engine in Rust with Native GPU Kernels" />
</p>

# Oktin

**Run AI language models on your own computer — fast, tiny, private, and simple.**

No chat UI. No agent bloat. No Python. No Docker. No wrappers.

Think of Oktin as the **quiet engine under the hood**. It does one job well: open a Hugging Face AI model file (`SafeTensors`) and turn your prompt into text on your laptop, desktop, or server. You can use Oktin as:
- a **tiny command-line app** (`oktin` — **1.55 MiB** with NVIDIA GPU support, **1.16 MiB** CPU-only),
- a **Rust library** (`oktin-engine`) inside your own app,
- a **C library** (`oktin-ffi`) for Python, Go, Node, Swift, Zig, or C#, or
- a **local API server** (`oktin-edge`) that works with OpenAI/Anthropic-compatible tools (like OpenCode or Claude Code).

<p>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.101%2B-black?style=flat-square" alt="Rust" height="20" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.1.4-black?style=flat-square" alt="Release v0.1.4" height="20" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-black?style=flat-square" alt="License" height="20" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/cargo--audit-0%20vulns-black?style=flat-square" alt="Security Audit" height="20" /></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/Dependencies-30%20crates-black?style=flat-square" alt="Dependencies" height="20" /></a>
  <a href="https://github.com/sponsors/oktin-labs"><img src="https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-black?style=flat-square" alt="Sponsor" height="20" /></a>
</p>

---

## Why People Choose Oktin

- **Tiny & clutter-free:** Only `30` crates total (**1.60 MiB** CUDA+NVRTC binary that dynamically loads your host NVIDIA driver, **1.19 MiB** CPU-only). Nothing extra runs in the background.
- **No file conversion:** Download standard decoder-only Hugging Face `SafeTensors` models (Llama, Qwen2/2.5, Mistral, Gemma-style) and memory-map (`mmap`) them directly — no GGUF conversion needed, and no duplicate converted weight copies wasting disk space. Pre-quantized packed checkpoints (`AWQ`/`GPTQ`), `PEFT`/LoRA adapters, diffusion models, and custom `auto_map` Python code are outside scope; experimental vision/audio projection paths are feature-gated (`--features vision`, `--features audio`). Optional `.oktin` cache makes restarts faster (`--verify-cache` checks file integrity).
- **Gentle on your laptop:** Automatically saves memory (`2-bit` to `8-bit` weights + compressed KV cache) and lowers its own priority when your computer gets busy or warm so your browser, music, and IDE stay smooth.
- **Private by default:** Talks over a private local socket (`0700` folder / `0600` file) with no open internet ports. Local inference already keeps prompts off external servers, and ZDR prevents local disk/HTTP gateway logging, chat history, and `.kv` spill files by default.
- **Free for any use:** Licensed under **`Apache-2.0`** — free for personal, school, or commercial projects, with an explicit patent grant.

*The engine runtime is pure Rust. GPU kernels are written directly in native GPU languages (`CUDA`, `HIP`, `Metal`, `Vulkan`).*

---

### Scope (What Oktin Is — and Isn't)

- **Is:** A single-node, embeddable headless LLM inference engine for standard decoder-only `SafeTensors` text-generation models (Rust runtime + native GPU kernels).
- **Isn't:** A distributed multi-node cluster server (like `vLLM`/`SGLang` at datacenter scale), a chat UI/agent app, or a model training/fine-tuning framework.

---

## How Oktin Compares (Pure LLM Inference Engines)

*Compared strictly against other 100% pure LLM inference engines (no chat apps, no general ML training frameworks).*

| Property | Oktin | `llama.cpp` | `vLLM` / `SGLang` | `TensorRT-LLM` |
| :--- | :--- | :--- | :--- | :--- |
| **Main job** | Pure headless LLM engine | Pure LLM engine | Pure LLM serving engine | Pure NVIDIA LLM engine |
| **Binary / install size** | **1.55 MiB** CUDA / **1.16 MiB** CPU-only | Multi-MiB C++ binary (+ backend libs) | GB-scale serving stack | GB-scale NVIDIA engine stack |
| **Dependencies** | **30** crates; zero Python, Docker, or `cuBLAS` | C/C++ toolchain; CUDA/`cuBLAS` optional | Python + CUDA serving dependencies | NVIDIA TensorRT / CUDA / NCCL |
| **Model format** | Direct HF `SafeTensors` (zero conversion) | Requires `GGUF` conversion | Direct HF `SafeTensors` | Requires TRT engine compilation |
| **Privacy by default** | `ZdrMode::Strict`, `0600` private socket, zero telemetry | Local CLI/server; privacy flags vary | HTTP server; logging/telemetry configurable | Serving runtime; host-managed privacy |
| **Laptop friendliness** | Elastic Governor (`auto` / `shared` / `dedicated`, PSI + thermal backoff, `BlockingSync` default) | Manual threads / GPU layers | Server-oriented; assumes dedicated GPU | Server-oriented; assumes dedicated GPU |
| **Ways to embed** | `oktin-engine` Rust SDK + 8-symbol `oktin-ffi` C-ABI + `oktin-edge` HTTP sidecar | C API (`libllama`) + HTTP server | Python/HTTP serving API | C++/Python TRT runtime |

---

## Quick Start (3 Simple Steps)

No technical setup required — copy and paste these 3 commands:

```bash
# 1. Install Oktin
curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash

# 2. Check your computer and get a recommended command
oktin doctor

# 3. Run an AI model (downloads SafeTensors automatically on first run)
oktin run Qwen/Qwen2.5-3B-Instruct "Explain Rust ownership in two sentences."
```

**On Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/oktin-labs/oktin/main/install.ps1 | iex
```

To build from source instead, run `./install.sh --from-source` (add `--cpu` or `--cuda` to pick a backend manually).

---

## Everyday CLI Commands

```bash
oktin doctor --reprobe --json          # check hardware + CPU speed (JSON output)
oktin parity --all-backends            # verify math accuracy across backends (18 ops)
oktin zdr --check --json               # confirm zero data is being saved to disk
oktin inspect Qwen/Qwen2.5-3B-Instruct --json # header-only compatibility & RAM/VRAM check
oktin bench --model qwen2.5-coder-1.5b --device gpu --runs 3 --json
oktin pull Qwen/Qwen2.5-3B-Instruct    # download a SafeTensors model (set HF_ENDPOINT to use a mirror)
oktin run Qwen/Qwen2.5-3B-Instruct "Explain Rust ownership."
echo "Explain Rust ownership." | oktin -q      # quiet piped text for scripts/bots
echo "Explain Rust ownership." | oktin --json-stream # NDJSON token stream for bots
oktin runs --limit 20                  # view opt-in timing receipts (no prompts stored)
oktin help serve                       # see options for any command
```

Other commands: `serve`/`up`, `list`/`ls`, `ps`, `show`, `stop`/`unload`, `rm [--cache]`, `trim`, `mode <auto|shared|dedicated>`, `tune`, `eval-kl`, `calibrate`, `launch`, `status`, `health`, `monitor`/`top`, `metrics`, `cache`, `schema`.

**Private by default (Zero Data Retention):** Local inference already keeps prompts off external servers; Oktin's `--zdr-mode strict` default governs local disk, RAM, and `oktin-edge` HTTP gateway retention (no `.kv` disk files, no `runs.jsonl` log, no shared cache between requests, memory wiped after use). Set `OKTIN_OFFLINE=1` to block all downloads.

Learn more: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/MEMORY_MODEL.md`](docs/MEMORY_MODEL.md) · [`docs/ZDR_POLICY.md`](docs/ZDR_POLICY.md) · [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) · [`docs/EMBEDDER_GUIDE.md`](docs/EMBEDDER_GUIDE.md) · [`docs/HF_LOCAL_APPS.md`](docs/HF_LOCAL_APPS.md) · [`examples/wrappers/`](examples/wrappers/)

### Run a Local OpenAI / Anthropic-Compatible API (`oktin-edge`)

```bash
# Terminal 1: start the Oktin inference daemon
oktin serve --model qwen2.5-3b-instruct --device auto --quant q4

# Terminal 2: start the local OpenAI/Anthropic HTTP gateway
oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback
```

Endpoints: `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`, `POST /v1/messages`, `POST /v1/messages/count_tokens`, `GET /v1/models/{id}`, `POST /tokenize`, `POST /detokenize`, `POST /v1/embeddings`, `POST /v1/rerank`, `POST /v1/classify`, `POST /v1/audio/transcriptions`, `POST /v1/mode`, `POST /v1/trim`, `GET /health`, `GET /metrics` (localhost-only by default; non-loopback bind requires API key).

*Structured output note:* `oktin-edge` and `oktin --json-stream` perform pure wire-format token-stream parsing (`<think>` → `reasoning_content` / `thinking_delta`, `<tool_call>` / `[TOOL_CALLS]` → `tool_calls` with `finish_reason: "tool_calls"`). Oktin **never** executes tools or runs an agent loop — your client app owns tool execution.

---

## Use Oktin Inside Your Own App

### Rust SDK (`oktin-engine`)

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

let receipt = engine.generate_text(
    "Explain Rust ownership.",
    &GenerateParams::default(),
    Arc::new(AtomicBool::new(false)),
    |event| {
        // TokenEvent::Delta | Done | Cancelled | Error
    },
)?;
```

### C Library (`oktin-ffi`)

Build the shared & static library (`include/oktin.h`):

```bash
cargo build --release --locked -p oktin-ffi
```

Exported functions: `oktin_abi_version`, `oktin_engine_load`, `oktin_engine_generate`, `oktin_engine_generate_text`, `oktin_engine_cancel`, `oktin_engine_trim`, `oktin_engine_stats_json`, `oktin_engine_free`.

---

## How Oktin Is Organized (4-Tier Architecture)

Every layer only depends on layers below it (enforced automatically by [`crates/oktin-engine/tests/workspace_dag.rs`](crates/oktin-engine/tests/workspace_dag.rs)):

| Tier | Crates | Plain-English Role |
| :--- | :--- | :--- |
| **Tier 0 — Foundations** | `oktin-protocol`, `oktin-hw`, `oktin-kv`, `oktin-loader`, `oktin-quant`, `oktin-scheduler`, `oktin-ipc` | Shared data types, safe logging, hardware & thermal detection, memory compression, fast model loading, private local socket |
| **Tier 1 — Contract** | `oktin-backend`, `oktin-tokenizer` | One shared 18-op rulebook & accuracy checker for all GPUs/CPUs, plus text-to-token conversion |
| **Tier 2 — Backends** | `oktin-core` (CPU), `oktin-cuda`, `oktin-rocm`, `oktin-metal`, `oktin-vulkan` | The actual math engines that run models on your CPU or GPU |
| **Tier 3 — Apps & APIs** | `oktin-engine`, `oktin-ffi`, `oktin-daemon`, `sidecars/oktin-edge` | The CLI, daemon, Rust library, C library, and local HTTP gateway you interact with |

### Backend Status

| Backend | Crate | Status |
| :--- | :--- | :--- |
| **CPU (SIMD + scalar)** | `oktin-core` | Implemented, tested, **hardware-validated** (`x86_64` AVX-512/AVX2); CI-compiled for `aarch64` with runtime NEON/dotprod dispatch, awaiting physical ARM64 receipt |
| **NVIDIA CUDA** | `oktin-cuda` | Implemented, tested, **hardware-validated** (`RTX 3050 Laptop GPU`, `Q4_G64`, `k8v4`) |
| **Vulkan 1.3** | `oktin-vulkan` | Implemented, compiled (`--features vulkan`), 18/18 FP64-free SPIR-V shaders validated (`glslangValidator`), live Vulkan 1.3 parity tested |
| **AMD ROCm / HIP** | `oktin-rocm` | Implemented, compiled, Parity Oracle tested; partial hardware receipt (dual-GPU detection verified on R9700 `gfx1201` + RX 7800 XT `gfx1101`, ROCm 7.2.4, PR #49) |
| **Apple Metal** | `oktin-metal` | Implemented, CI-compiled (`macos-latest`), Parity Oracle tested; awaiting Apple Silicon receipt |

*Honesty note: non-NVIDIA backends remain CI-checked, awaiting hardware receipts.* Help verify your hardware by running [`scripts/verify_hardware.sh`](scripts/verify_hardware.sh) and submitting a [Benchmark Receipt](.github/ISSUE_TEMPLATE/benchmark_receipt.yml).

---

## Real-World Speed (`v0.1.3`, `RTX 3050 Laptop GPU` 4 GiB, Q4, 3-run median)

*On a modest 4 GiB laptop GPU, `v0.1.3` starts replying nearly **3× faster** on long prompts while keeping the CPU **13 °C–27 °C cooler**.*

| Model | Prompt | First Word Time (`p50` TTFT, Before → After) | Speedup | Writing Speed (Median) | CPU / GPU Temp |
| :--- | :--- | ---: | :---: | ---: | :---: |
| `qwen2.5-coder-1.5b` | Short | `37.35 ms` → **`35.53 ms`** | **1.05×** | **167.28 tok/s** | **`67.0 °C / 67.3 °C`** |
| `qwen2.5-coder-1.5b` | Long (~256 tok) | `601.45 ms` → **`204.67 ms`** | **2.94× (-66.0%)** | **129.36 tok/s** | **`75.0 °C / 71.6 °C`** |
| `qwen2.5-3b-instruct` | Short | `78.79 ms` → **`70.56 ms`** | **1.12×** | **90.86 tok/s** | **`73.0 °C / 73.9 °C`** |
| `qwen2.5-3b-instruct` | Long (~256 tok) | `1,267.38 ms` → **`459.33 ms`** | **2.76× (-63.8%)** | **72.63 tok/s** | **`82.0 °C / 82.4 °C`** |

- **Cooler laptops by default (`cudaDeviceScheduleBlockingSync`):** Stops CUDA from burning a CPU core while waiting for the GPU (`-13 °C to -27 °C` CPU temp). Power users on dedicated servers can opt into spin-wait with `OKTIN_CUDA_SPIN=1`.
- **Faster prompt reading (Mini-LLM-BLAS, zero `cuBLAS`):** INT8 `__dp4a` double-buffered SMEM Q4_G64 prefill (`M >= 32`) is **1.86×–4.80× faster** (up to **9.25 TF/s** on 4 GiB laptop GPU; parity `1.79e-7..2.98e-7`), and BF16 tiled prefill (`M > 64`) is **1.45×–1.73× faster**.
- **Release file sizes (`v0.1.4`):** `oktin` CPU-only **1,249,824 B** (`1.192 MiB`, `<= 1.40 MiB` gate), `oktin` CUDA+NVRTC **1,680,936 B** (`1.603 MiB`, `<= 1.80 MiB` gate), `oktin-edge` **503,112 B** (`0.480 MiB`), `30` crates total.

### CPU-Only Small Models (`v0.1.3`, `Intel Core i5-11400H` 6C/12T, AVX-512 VNNI, 9 threads, Q4, 3-run median)

| Model | `p50` TTFT | `p99` TTFT | Median Decode | Power (Efficiency) |
| :--- | ---: | ---: | ---: | ---: |
| `smollm2-360m-instruct` | **`87.02 ms`** | `90.29 ms` | **`75.10 tok/s`** | `10.53 W` (`7.13 tok/s/W`) |
| `qwen2.5-0.5b-instruct` | **`81.27 ms`** | `86.93 ms` | **`73.87 tok/s`** | `5.39 W` (`13.70 tok/s/W`) |
| `qwen2.5-coder-1.5b` | **`266.09 ms`** | `266.21 ms` | **`19.12 tok/s`** | `5.45 W` (`3.51 tok/s/W`) |

Reproduce with: `oktin bench --model <name> --device cpu --quant q4 --runs 3 --json`.

*Honesty note: non-AVX-512 `x86_64` and ARM64 CPUs will differ; community [Benchmark Receipts](.github/ISSUE_TEMPLATE/benchmark_receipt.yml) are welcome.*

---

## Verification (For Developers & Auditors)

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo deny --all-features check
cargo audit --deny warnings
oktin parity --all-backends
oktin doctor --reprobe --json | python3 -m json.tool
./scripts/verify_hardware.sh            # sanitized JSON + Markdown receipt (add --model <name> --runs 3)
```

---

## Contributors

Thanks to everyone who has contributed to Oktin through code, pull requests, bug reports, and hardware receipts (auto-updated daily, sorted by contributions, top 20):

<!-- CONTRIBUTORS:START -->
<table>
  <tr>
    <td align="center" width="110"><a href="https://github.com/alifakbxr"><img src="https://avatars.githubusercontent.com/u/65815803?v=4&s=64" width="64" height="64" alt="@alifakbxr" /><br /><sub><b>@alifakbxr</b></sub></a><br /><sub>PR</sub></td>
    <td align="center" width="110"><a href="https://github.com/tuwchia"><img src="https://avatars.githubusercontent.com/u/13282807?v=4&s=64" width="64" height="64" alt="@tuwchia" /><br /><sub><b>@tuwchia</b></sub></a><br /><sub>Issue · PR</sub></td>
    <td align="center" width="110"><a href="https://github.com/AnandaAp"><img src="https://avatars.githubusercontent.com/u/42529423?v=4&s=64" width="64" height="64" alt="@AnandaAp" /><br /><sub><b>@AnandaAp</b></sub></a><br /><sub>PR</sub></td>
    <td align="center" width="110"><a href="https://github.com/mf450s"><img src="https://avatars.githubusercontent.com/u/85843054?v=4&s=64" width="64" height="64" alt="@mf450s" /><br /><sub><b>@mf450s</b></sub></a><br /><sub>Issue · PR</sub></td>
    <td align="center" width="110"><a href="https://github.com/mhndayesh"><img src="https://avatars.githubusercontent.com/u/206111602?v=4&s=64" width="64" height="64" alt="@mhndayesh" /><br /><sub><b>@mhndayesh</b></sub></a><br /><sub>Issue</sub></td>
  </tr>
</table>
<!-- CONTRIBUTORS:END -->

See code commit history on [GitHub Contributors](https://github.com/oktin-labs/oktin/graphs/contributors).

---

## License

Licensed under **[Apache License 2.0](LICENSE)** (see also **[NOTICE](NOTICE)**). Free to use, modify, embed, and build anything on top of Oktin for personal, academic, or commercial purposes.

[`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`CHANGELOG.md`](CHANGELOG.md)
