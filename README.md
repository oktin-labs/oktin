<p>
  <img src="assets/oktin-banner.svg" width="100%" alt="Oktin — Headless LLM Inference Engine in Rust with Native GPU Kernels" />
</p>

# Oktin

**Ultra-lightweight pure-Rust headless AI inference engine with native GPU kernels.**

Direct `SafeTensors`. Zero conversion. Zero Python. Zero Docker. Private by default.

<p>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.101%2B-black?style=flat-square" alt="Rust" height="20" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.1.4.1-black?style=flat-square" alt="Release v0.1.4.1" height="20" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-black?style=flat-square" alt="License" height="20" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/cargo--audit-0%20vulns-black?style=flat-square" alt="Security Audit" height="20" /></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/Dependencies-30%20crates-black?style=flat-square" alt="Dependencies" height="20" /></a>
  <a href="https://github.com/sponsors/oktin-labs"><img src="https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-black?style=flat-square" alt="Sponsor" height="20" /></a>
</p>

---

## Highlights

- **Tiny binaries (`30` crates):** **`1.19 MiB`** CPU-only (`1,249,824 B`) · **`1.60 MiB`** CUDA+NVRTC (`1,680,936 B`) · **`0.48 MiB`** `oktin-edge` (`503,112 B`).
- **Direct `SafeTensors`:** Memory-maps standard Hugging Face checkpoints straight from disk with no GGUF conversion (optional `.oktin` cache with `--verify-cache`). Excludes pre-quantized `AWQ`/`GPTQ`, `PEFT`/LoRA, and `auto_map` Python code.
- **Multimodal & modern architectures:** CUDA `embed`/`rerank`/`classify` (`BERT`, `RoBERTa`, `XLM-R`, `BGE-M3`), `Qwen3.5` Gated DeltaNet (`O(1)` linear attention), Sparse MoE (`Mixtral`, `Qwen2/3-MoE`), `Gemma 2/3`, `Phi-3/4`, pure-Rust `BitNet b1.58`, and feature-gated `vision` (RFC 1951 PNG) / `audio` (Whisper).
- **Gentle & private by default:** Fast-TurboQuant FWHT `i8` KV, `--memory-guard`, Elastic Governor (`cudaDeviceScheduleBlockingSync` lowers laptop CPU temps), and `--zdr-mode strict` (RAM-only, `0700`/`0600` local socket, no logs or `.kv` spill).
- **Embeddable everywhere:** CLI (`--json`, `--json-stream`), Rust SDK (`oktin-engine`), 8-symbol C-ABI (`oktin-ffi` + `oktin.h`), and OpenAI/Anthropic gateway (`oktin-edge`).

---

## Quick Start

```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash

# Check hardware & run a model directly from Hugging Face
oktin doctor
oktin run Qwen/Qwen3-1.7B "Explain Rust ownership in two sentences."
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/oktin-labs/oktin/main/install.ps1 | iex
```

**From source:** `./install.sh --from-source` (optional `--cpu` or `--cuda`). **Offline mode:** `OKTIN_OFFLINE=1`.

---

## Common Commands

```bash
oktin doctor --reprobe --json                # hardware & backend report
oktin parity --all-backends                  # 18-op accuracy & live backend parity
oktin zdr --check --json                     # verify strict zero data retention
oktin inspect Qwen/Qwen3-1.7B --json         # header-only compat & RAM/VRAM estimate
oktin bench --model qwen3-1.7b --device gpu --runs 2 --json
echo "Hi" | oktin -q                         # quiet piped stdout for scripts/bots
echo "Hi" | oktin --json-stream              # NDJSON stream (<think> / <tool_call> parsed)
```

### Local OpenAI / Anthropic Gateway (`oktin-edge`)

```bash
oktin serve --model qwen3-1.7b --device auto --quant q4
oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback
```

Routes: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `GET /v1/models/{id}`, `/tokenize`, `/detokenize`, `/v1/embeddings`, `/v1/rerank`, `/v1/classify`, `/v1/audio/transcriptions`, `/v1/mode`, `/v1/trim`, `/health`, `/metrics`. *(Non-loopback bind requires an API key; Oktin only parses wire envelopes and never executes tools or agent loops.)*

---

## Measured Benchmarks (`v0.1.4` / `v0.1.4.1`, `RTX 3050 Laptop` 4 GiB, Q4)

| Model | Backend | Load | TTFT | Decode (Median) | Peak RSS / VRAM |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `qwen2.5-coder-1.5b` | CUDA (`3` runs) | `240.99 ms` | `35.43 ms` (`p50`) | **`170.91 tok/s`** | `1,071 MiB` / `804 MiB` |
| `qwen3-1.7b` | CUDA (`2` runs) | — | `39.6 ms` (`avg`) | **`142.97 tok/s`** | `466 MiB` / `1,145 MiB` |
| `qwen3-1.7b` | CPU Q4 | — | `402.55 ms` | **`15.46 tok/s`** | `1,205 MiB` / — |

*Mini-LLM-BLAS INT8 `__dp4a` Q4_G64 prefill (zero `cuBLAS`) and `cudaDeviceScheduleBlockingSync` default; opt into spin-wait with `OKTIN_CUDA_SPIN=1`.*

---

## Comparison (Pure LLM Inference Engines)

| | Oktin | `llama.cpp` | `vLLM` / `SGLang` | `TensorRT-LLM` |
| :--- | :--- | :--- | :--- | :--- |
| **Binary / size** | **1.19–1.60 MiB** | Multi-MiB C++ (+ libs) | GB-scale stack | GB-scale stack |
| **Dependencies** | **30** crates; no Python/Docker/`cuBLAS` | C/C++ (+ CUDA opt.) | Python + CUDA | TensorRT + CUDA + NCCL |
| **Model format** | Direct HF `SafeTensors` | `GGUF` conversion | Direct HF `SafeTensors` | TRT engine compile |
| **Privacy default** | `ZdrMode::Strict`, `0600` socket | Flags vary | Configurable | Host-managed |
| **Embed surfaces** | Rust SDK + C-ABI + `oktin-edge` | C API + HTTP | Python / HTTP | C++ / Python |

---

## Backends & Architecture

4-tier DAG enforced by [`workspace_dag.rs`](crates/oktin-engine/tests/workspace_dag.rs): **Tier 0** Foundations (`protocol`, `hw`, `kv`, `loader`, `quant`, `scheduler`, `ipc`) → **Tier 1** Contract (`backend`, `tokenizer`) → **Tier 2** Backends (`core`, `cuda`, `rocm`, `metal`, `vulkan`) → **Tier 3** Surfaces (`engine`, `ffi`, `daemon`, `oktin-edge`).

| Backend | Crate | Status |
| :--- | :--- | :--- |
| **CPU (SIMD)** | `oktin-core` | **Hardware-validated** (`x86_64` AVX2/AVX-512); ARM64 CI-compiled awaiting receipt |
| **NVIDIA CUDA** | `oktin-cuda` | **Hardware-validated** (`RTX 3050 Laptop`, `Q4_G64`, `k8v4`, live GDN parity) |
| **AMD ROCm / HIP** | `oktin-rocm` | Daemon `Q4_G64` dispatch (`rocm_loader.rs`) & 6-kernel live HIP parity wired (#65); partial receipts (#49/#53); live daemon verification pending (#54) |
| **Vulkan 1.3** | `oktin-vulkan` | 18/18 FP64-free SPIR-V validated (`glslangValidator`), live parity tested; awaiting receipts |
| **Apple Metal** | `oktin-metal` | CI-compiled (`macos-latest`), Parity Oracle tested; awaiting Apple Silicon receipt |

Help verify your hardware: `./scripts/verify_hardware.sh` → [Benchmark Receipt](.github/ISSUE_TEMPLATE/benchmark_receipt.yml).

---

## Docs & Verification

[`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`MEMORY_MODEL.md`](docs/MEMORY_MODEL.md) · [`ZDR_POLICY.md`](docs/ZDR_POLICY.md) · [`REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) · [`EMBEDDER_GUIDE.md`](docs/EMBEDDER_GUIDE.md) · [`ROADMAP.md`](ROADMAP.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md)

```bash
cargo fmt --all -- --check && cargo clippy --locked --workspace --all-targets -- -D warnings && cargo test --locked --workspace
```

---

## Contributors

<a href="https://github.com/oktin-labs/oktin/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=oktin-labs/oktin&max=20&columns=10" alt="Oktin Contributors" />
</a>

See the full live list on [GitHub Contributors](https://github.com/oktin-labs/oktin/graphs/contributors) *(if a recent contributor's avatar isn't visible yet, the CDN cache refreshes automatically within ~72 hours)*.

---

Licensed under **[Apache License 2.0](LICENSE)** ([`NOTICE`](NOTICE)).
