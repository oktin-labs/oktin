<p>
  <img src="assets/oktin-banner.svg?v=0.1.4.5" width="100%" alt="Oktin — Headless LLM Inference Engine in Rust with Native GPU Kernels" />
</p>

# Oktin

**Ultra-lightweight pure-Rust headless AI inference engine with native GPU kernels.**

Direct `SafeTensors`. Zero conversion. Zero Python. Zero Docker. Private by default.

<p>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.101%2B-CE422B?style=flat-square&logo=rust&logoColor=white" alt="Rust" height="20" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.1.4.5-0969DA?style=flat-square" alt="Release v0.1.4.5" height="20" /></a>
  <a href="https://github.com/oktin-labs/oktin/releases"><img src="https://img.shields.io/github/downloads/oktin-labs/oktin/total?style=flat-square&color=2DA44E&label=Downloads" alt="GitHub Downloads" height="20" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-BF8700?style=flat-square" alt="License" height="20" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/cargo--audit-0%20vulns-2DA44E?style=flat-square" alt="Security Audit" height="20" /></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/Runtime%20Deps-5%20crates-8250DF?style=flat-square" alt="Direct Runtime Dependencies" height="20" /></a>
  <a href="https://github.com/sponsors/alifakbxr"><img src="https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-DB61A2?style=flat-square&logo=githubsponsors&logoColor=white" alt="Sponsor" height="20" /></a>
</p>

---

## Highlights

- **Tiny binaries (`5` direct external runtime crates):** **`<= 1.5 MiB`** CPU-only (`1,572,864 B` cap) · **`< 2.0 MiB`** CUDA+NVRTC (`2,097,152 B` cap) · **`oktin-edge`** HTTP sidecar. See [release-metadata.json](release-metadata.json).
- **Direct `SafeTensors`:** Memory-maps standard Hugging Face checkpoints straight from disk with no GGUF conversion (optional `.oktin` cache with `--verify-cache`). Excludes pre-quantized `AWQ`/`GPTQ`, `PEFT`/LoRA, and `auto_map` Python code.
- **Multimodal & modern architectures:** CUDA `embed`/`rerank`/`classify` (`BERT`, `RoBERTa`, `XLM-R`, `BGE-M3`), `Qwen3.5` Gated DeltaNet (`O(1)` linear attention), Sparse MoE (`Mixtral`, `Qwen2/3-MoE`), `Gemma 2/3`, `Phi-3/4`, pure-Rust `BitNet b1.58`, and feature-gated `vision` (RFC 1951 PNG) / `audio` (Whisper).
- **Gentle & private by default:** Fast-TurboQuant FWHT `i8` KV, `--memory-guard`, Elastic Governor (`cudaDeviceScheduleBlockingSync` lowers laptop CPU temps), and `--zdr-mode strict` (RAM-only, `0700`/`0600` local socket, no logs or `.kv` spill).
- **Embeddable everywhere:** CLI (`--json`, `--json-stream`), Rust SDK (`oktin-engine`), 8-symbol C-ABI (`oktin-ffi` + `oktin.h`), and OpenAI/Anthropic gateway (`oktin-edge`).

---

## Quick Start

```bash
# Linux / macOS — installs latest release (v0.1.4.5)
curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash

# Check hardware & run a model directly from Hugging Face
oktin doctor
oktin run Qwen/Qwen3-1.7B "Explain Rust ownership in two sentences."
```

**Windows (PowerShell) — installs latest release (`v0.1.4.5`):**
```powershell
irm https://raw.githubusercontent.com/oktin-labs/oktin/main/install.ps1 | iex
```

**From source:** `./install.sh --from-source` (optional `--cpu`, `--cuda`, `--rocm`, `--metal`, `--vulkan`). **Offline mode:** `OKTIN_OFFLINE=1`.

### Documentation

- **Beginner:** [Getting Started](docs/GETTING_STARTED.md) · [Installation](docs/INSTALLATION.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)
- **Intermediate:** [CLI Reference](docs/CLI_REFERENCE.md) · [Continuous Batching](docs/CONTINUOUS_BATCHING.md) · [ZDR Policy](docs/ZDR_POLICY.md) · [Prefix Snapshots](docs/PREFIX_SNAPSHOTS.md)
- **Advanced / Developer:** [Architecture](docs/ARCHITECTURE.md) · [Memory Model](docs/MEMORY_MODEL.md) · [Embedder Guide](docs/EMBEDDER_GUIDE.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Binary Size Budget](docs/BINARY_SIZE_BUDGET.md)

---

## Common Commands

```bash
oktin config --json                          # resolved zero-config defaults & env overrides
oktin doctor --reprobe --json                # hardware & backend report
oktin update --check                         # check for latest release (SHA-256 verified)
oktin models                                 # list locally installed models (aliases: list, ls)
oktin parity --all-backends                  # 18-op accuracy & live backend parity
oktin zdr --check --json                     # verify strict zero data retention
oktin inspect Qwen/Qwen3-1.7B --json         # header-only compat & RAM/VRAM estimate
oktin bench --model qwen3-1.7b --device gpu --runs 2 --json
echo "Hi" | oktin -q                         # quiet piped stdout for scripts/bots
echo "Hi" | oktin --json-stream              # NDJSON stream (<think> / <tool_call> parsed)
```

### Speculative decoding

Set `OKTIN_SPECULATIVE` for processes you start, or use `--speculative` to override it for one launch. The setting applies to `oktin serve` / `up`, daemons started by `run`, `bench` or piped input, and workers launched by `oktin-edge --worker-bin`. An already running daemon or external worker keeps its own settings.

```bash
oktin serve --model "$MODEL" --speculative ngram --speculative-adaptive
oktin run "$MODEL" --speculative off
oktin serve --device gpu --model "$MODEL" --speculative draft --draft-model "$DRAFT"
```

The daemon supports `off`, greedy suffix `ngram`, and `draft` with a supplied draft model and CUDA execution. Explicit `off` suppresses both legacy n-gram settings and draft weight loading. Without either new setting, legacy `--speculative-ngram`, `OKTIN_SPECULATIVE_NGRAM=1` and `--draft-model` still apply. No draft is selected automatically.

`--speculative-adaptive` is an optional per-request controller for CPU n-gram and CUDA n-gram or draft speculation. It measures single-token and speculative throughput, adjusts the lookahead up to `--speculative-k` (1–8), and temporarily bypasses slow drafts before retrying them. Timing excludes token-stream callbacks. Speculation remains exact greedy verification, and the flag has no effect when speculation is off. Fixed lookahead remains the default; results depend on the model, workload, and hardware.

Edge passes the chosen mode to its child as `OKTIN_SPECULATIVE`. The worker determines which modes it implements, including `mtp` and `dflash2`. The standard daemon rejects those two modes at startup.

### Local OpenAI / Anthropic Gateway (`oktin-edge`)

```bash
oktin serve --model qwen3-1.7b --device auto --quant q4
oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback
```

Routes: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `GET /v1/models/{id}`, `/tokenize`, `/detokenize`, `/v1/embeddings`, `/v1/rerank`, `/v1/classify`, `/v1/audio/transcriptions`, `/v1/mode`, `/v1/trim`, `/health`, `/metrics`. *(Non-loopback bind requires an API key; Oktin only parses wire envelopes and never executes tools or agent loops.)*

To enable the optional loop guard, add `"loop_guard": true` at the top level of an inference request. It stops four or more exact cycles of 1–16 generated token IDs spanning at least 32 tokens, and reports `loop_guard` as the finish reason (`incomplete_details.reason` for Responses). For chat or Messages history it also rejects three identical completed tool call/result pairs, or three alternating pairs, with HTTP 409 and error code `loop_guard`. It matches complete, single tool calls and their associated results exactly; a new user turn or a changed result clears the pattern. The guard is disabled by default and may stop intentional repetition when enabled. Direct UDS clients can opt in with `loop_guard=1` in `session.config`, setting `target_id` to the subsequent inference request ID.

#### Model IDs and aliases

Use the exact daemon ID from `GET /v1/models` as the target. For a daemon listing `qwen3-1.7b`, the following command also exposes `org/chat` and `legacy`.

```bash
oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback \
  --model-alias org/chat=qwen3-1.7b --model-alias legacy=qwen3-1.7b
curl http://127.0.0.1:8080/v1/models/org/chat
curl http://127.0.0.1:8080/v1/models/org%2Fchat
```

Both URLs look up the same ID. Edge decodes the path once. Send the literal name `"model":"org/chat"` in JSON. Edge sends the target to the daemon and keeps the requested name in client responses. The daemon still controls which weights are loaded.

Aliases take precedence over matching daemon IDs. The list and detail routes expose an alias only while its target is listed. Its `root` identifies the target. Inference forwards the configured target directly, without a discovery round trip. Duplicate names, chains, cycles and aliases in dedicated worker mode are rejected at startup.

---

#### Continuous batching and PagedAttention

For resident text models, run `oktin serve --model qwen3-1.7b --device gpu --quant q4 --max-num-seqs 4 --max-model-len 8192` and start Edge as above. The default pool holds four full contexts in this example. Use `--kv-cache-tokens` to set a smaller shared pool. See [capacity planning, supported backends and tests](docs/CONTINUOUS_BATCHING.md).

#### Dedicated JSON workers and screenshot grounding

Use `oktin-edge --bind 127.0.0.1:8081 --no-auth-loopback --socket /tmp/oktin-point/point.sock --worker-bin /path/to/owl-point` for a dedicated worker. Edge starts the program with `OKTIN_WORKER_SOCKET` set to the same private path. For a separately supervised worker use `--worker` with `--socket` instead. Give each worker a distinct socket in a private runtime directory.

The gateway handles HTTP, loopback and API-key policy, admission and metering. POST `/v1/point` accepts JSON containing a base64 PNG and target. A compatible point worker returns a proposal requiring review. One proposal may be in flight per gateway. The body limit is 16 MiB for point and chat, 2 MiB for text workers. GET `/health` checks the worker. Use `oktin-edge --bind 127.0.0.1:8081 --check` for a local probe.

Dedicated workers receive a standard IPC request with the original JSON in `prompt` and the gateway tenant in `system`. They can return bounded JSON deltas or, for a streaming chat request, complete `worker.sse` events. A final `worker.done` carries status and usage. GET `/v1/models/{id}` sends the full decoded ID to the worker. Regular daemon routes keep their default behavior when worker mode is off.

[Qwen4 35B and Flash Next NVFP4](docs/QWEN4.md) run in `oktin serve` on a single Blackwell GPU. Both support streaming text and opt-in in-memory prefix reuse. Qwen4 35B supports four concurrent 128K contexts.

## Measured Benchmarks (`v0.1.4.5`, Q4)

| Model | Hardware / Backend | Load | TTFT | Decode | Peak RSS / VRAM |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `qwen3-1.7b` | `A100-SXM4-40GB` (`sm_80`, `k8v4`, #100) | — | `26.18 ms` | **`387.84 tok/s`** | `3,171 MiB` VRAM |
| `qwen3-14b` | `A100-SXM4-40GB` (`sm_80`, `k8v4`, #100) | — | `161.30 ms` | **`103.42 tok/s`** | `11,915 MiB` VRAM |
| `qwen2.5-3b-instruct` | `RTX 2080 Ti` (`sm_75`, Win11, #39) | — | `26.54 ms` | **`200.16 tok/s`** | — |
| `qwen3-1.7b` | `RTX 3050 Laptop` (`sm_86`, 4 GiB) | `380.75 ms` | `53.28 ms` | **`159.93 tok/s`** | `497 MiB` / `1,117 MiB` |
| `qwen3-4b` | `Tesla T4` (`sm_75`, 15 GiB, Colab 8vCPU) | `576 ms` | `39.3 ms` | **`90.71 tok/s`** | `425 MiB` / `2,701 MiB` |
| `qwen2.5-0.5b-instruct` | `RX 9070 XT` (`gfx1201`, WSL2 ROCm, #54) | `2,914 ms` | `71.10 ms` | **`117.22 tok/s`** | `2,141 MiB` / `313 MiB` |
| `qwen2.5-1.5b-instruct` | `Radxa Dragon Q8B` (ARM64 CPU, #95) | `5,681 ms` | `509.68 ms` | **`24.39 tok/s`** | `894 MiB` RSS |
| `qwen2.5-1.5b-instruct` | `Radxa Cubie A5E` (ARM64 `A55`, #97) | `112.2 s` | `4,646 ms` | **`4.04 tok/s`** | `840 MiB` RSS |

*Mini-LLM-BLAS INT8 `__dp4a`/MMA Q4_G64 prefill (zero `cuBLAS`), fused GPU Gumbel-Max sampling, and `cudaDeviceScheduleBlockingSync` default; opt into spin-wait with `OKTIN_CUDA_SPIN=1`.*

---

## Comparison (Pure LLM Inference Engines)

| | Oktin | `llama.cpp` | `vLLM` / `SGLang` | `TensorRT-LLM` |
| :--- | :--- | :--- | :--- | :--- |
| **Binary / size** | **1.31–1.80 MiB** | Multi-MiB C++ (+ libs) | GB-scale stack | GB-scale stack |
| **Dependencies** | **30** crates; no Python/Docker/`cuBLAS` | C/C++ (+ CUDA opt.) | Python + CUDA | TensorRT + CUDA + NCCL |
| **Model format** | Direct HF `SafeTensors` | `GGUF` conversion | Direct HF `SafeTensors` | TRT engine compile |
| **Privacy default** | `ZdrMode::Strict`, `0600` socket | Flags vary | Configurable | Host-managed |
| **Embed surfaces** | Rust SDK + C-ABI + `oktin-edge` | C API + HTTP | Python / HTTP | C++ / Python |

---

## Backends & Architecture

4-tier DAG enforced by [`workspace_dag.rs`](crates/oktin-engine/tests/workspace_dag.rs): **Tier 0** Foundations (`protocol`, `hw`, `kv`, `loader`, `quant`, `scheduler`, `ipc`) → **Tier 1** Contract (`backend`, `tokenizer`) → **Tier 2** Backends (`core`, `cuda`, `rocm`, `metal`, `vulkan`) → **Tier 3** Surfaces (`engine`, `ffi`, `daemon`, `oktin-edge`).

| Backend | Crate | Status |
| :--- | :--- | :--- |
| **CPU (SIMD)** | `oktin-core` | **Hardware-validated** (`x86_64` AVX2/AVX-512 + `ARM64` NEON/dotprod #95/#97) |
| **NVIDIA CUDA** | `oktin-cuda` | **Hardware-validated** (`A100 sm_80`, `L4 sm_89`, `T4 sm_75`, `RTX 2080 Ti sm_75`, `RTX 3050 sm_86`, `MX130 sm_50`; #39/#100) |
| **AMD ROCm / HIP** | `oktin-rocm` | **Hardware-validated** (`RX 9070 XT gfx1201`, WSL2 ROCm 7.2.3: `117.22 tok/s`, 8/8 live HIP parity, #54) |
| **Vulkan 1.3** | `oktin-vulkan` | **Shader/compute-validated** (`Intel Arc A750`, 18/18 SPIR-V + `VK_LAYER_KHRONOS_validation` 0 errors, `DEVICE_LOCAL` staging, live parity) |
| **Apple Metal** | `oktin-metal` | CI-compiled (`macos-latest`), Parity Oracle tested; awaiting Apple Silicon receipt |

Help verify your hardware: `./scripts/verify_hardware.sh` → [Benchmark Receipt](.github/ISSUE_TEMPLATE/benchmark_receipt.yml).

---

## Docs & Verification

[`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`MEMORY_MODEL.md`](docs/MEMORY_MODEL.md) · [`ZDR_POLICY.md`](docs/ZDR_POLICY.md) · [`REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) · [`EMBEDDER_GUIDE.md`](docs/EMBEDDER_GUIDE.md) · [`ROADMAP.md`](ROADMAP.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md)

```bash
cargo fmt --all -- --check && cargo clippy --locked --workspace --all-targets -- -D warnings && cargo test --locked --workspace
```

---

## Sponsors

Oktin is built and maintained independently as a 100% open-source Apache-2.0 project with no paywalled features. Sponsorships go directly toward cloud GPU testing (T4, L4, A100, ROCm), real hardware test devices (ARM64 SBCs, low-VRAM GPUs, Intel Arc), and cross-platform validation.

<a href="https://github.com/sponsors/alifakbxr">
  <img src="https://img.shields.io/badge/Sponsor%20on%20GitHub-alifakbxr-black?style=for-the-badge&logo=githubsponsors" alt="Sponsor alifakbxr on GitHub" />
</a>

[Become a sponsor on GitHub Sponsors](https://github.com/sponsors/alifakbxr) (monthly tiers from $5/mo and one-time tiers available).

---

Licensed under **[Apache License 2.0](LICENSE)** ([`NOTICE`](NOTICE)).
