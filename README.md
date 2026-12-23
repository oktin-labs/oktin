<p>
  <img src="assets/oktin-banner.svg" width="100%" alt="Oktin — Clean-Slate Local LLM Inference Runtime in Rust" />
</p>

# Oktin

LLM inference in Rust with minimal setup and minimal memory footprint.

Oktin loads standard Hugging Face `SafeTensors` (single-file and sharded) and native `.oktin` weights directly via zero-copy `mmap`, quantizes in-situ to `Q4_G64` on load, and runs across CPU (AVX-512 VNNI / AVX2+FMA) and GPU or hybrid CPU+GPU execution modes — with no `llama.cpp`, Ollama, or Python runtime wrapper.

<p>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.85%2B-black?style=flat-square" alt="Rust" height="20" /></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-black?style=flat-square" alt="License" height="20" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/cargo--audit-0%20vulns-black?style=flat-square" alt="Security Audit" height="20" /></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/Format-SafeTensors%20%7C%20.oktin-black?style=flat-square" alt="Format" height="20" /></a>
</p>

---

## Key Properties

- **Direct SafeTensors & `.oktin` loading:** Zero-copy `mmap` with `MADV_DONTNEED` page reclamation so host RAM stays low even on multi-shard checkpoints.
- **Native `Q4_G64` quantization:** Quantizes weights on load with optional persistent on-disk `.oktin` cache (`2.78x` faster engine load, `3.17x` faster startup on subsequent runs).
- **Hardware-aware execution:** Automatic CPU, GPU, and hybrid CPU+GPU layer offloading with explicit VRAM/RAM budgets, untied `lm_head` accounting, and optional `Q8` (`-48.5%` KV VRAM) and hybrid `K8V4` (`-61.0%` KV VRAM) KV caches.
- **Minimal, local-first security:** Daemon communicates exclusively over a `0600` Unix Domain Socket (no open TCP ports by default). OpenAI-compatible HTTP/SSE access is isolated in the optional `oktin-edge` gateway.
- **Honest, reproducible benchmarks:** Every number below is measured on real hardware with [`benches/h2h/run_h2h.py`](benches/h2h/run_h2h.py) — no synthetic scores or cherry-picked prompts.

---

## Benchmarks & Leaderboard

All engines were benchmarked on the **same machine**, **same prompt**, **`ctx=2048`**, **`temperature=0`**, **`max_tokens=256`**, **1 warm-up + 3 measured runs** using [`benches/h2h/run_h2h.py`](benches/h2h/run_h2h.py).

- **Host:** Pop!\_OS Linux x86\_64, Intel Core i5-11400H (6 physical / 12 logical cores, AVX-512 VNNI / AVX2 / FMA, 18.3 GB/s DDR4), 15.4 GB RAM, 4 GB discrete laptop GPU (RTX 3050 Mobile).
- **Fairness notes:**
  - Oktin quantizes SafeTensors in-situ to **`Q4_G64`** (symmetric 4-bit, group size 64). `llama-server`, `Ollama`, and `KoboldCpp` run the exact same **`Q4_K_M` GGUF** weights.
  - Decode speed and TTFT are reported separately. Latest live H2H (`ctx=2048`, `temp=0`, `max_tokens=256`, continuous 150 ms power sampling):
    - **`Qwen2.5-Coder-1.5B` GPU:** Oktin **`169.60 tok/s`** (`+18.6%` vs `llama-server b13562` `143.06 tok/s`, `+49.3%` vs `Ollama 0.32.5` `113.56 tok/s`), warm TTFT **`6.1 ms`** (`2.44×` faster vs `llama-server`), `1054 MiB` VRAM, `288 MiB` RSS, `0.41 MJ/Mtok`, SLO `3/3`.
    - **`Qwen2.5-3B-Instruct` GPU (`k8v4`):** Oktin **`91.41 tok/s`** (`+13.5%` vs `llama-server b13562` `80.54 tok/s`, `+31.9%` vs `Ollama 0.32.5` `69.31 tok/s`), warm TTFT **`11.2 ms`** (`2.07×` faster vs `llama-server`), `1828 MiB` VRAM, `290 MiB` RSS, `0.77 MJ/Mtok`, SLO `3/3`.

### Where Oktin Still Loses (Honest Trade-Offs)

- **Cold first-request TTFT vs `llama-server b13562`:** `llama-server` is currently faster on cold prefill (`63.9 ms` vs `70.2 ms` on `1.5B`; `71.9 ms` vs `120.4 ms` on `3B`).
- **High-concurrency datacenter serving:** `vLLM` and `SGLang` remain the right choice for 50+ concurrent enterprise requests on H100/A100 GPUs.
- **Non-CUDA GPU full decode parity:** `oktin-vulkan` is live-verified for GEMV + RMSNorm + multi-layer resident residual compute (`VulkanResidentModel`); `oktin-rocm` and `oktin-metal` expose matching resident weight APIs (`RocmResidentWeight` / `MetalResidentWeight`) and await physical AMD/Apple Silicon benchmark runs. Full autoregressive transformer decode loops currently execute on CUDA and CPU.
- **Extreme low-bit quality (`Q2_I64` / `E8P`):** `Q2_I64` remains experimental until full WikiText-2 PPL/KL calibration receipts are embedded. Optional 2-bit `E8P` (`--features quant-e8p`) is unit-tested against naive 2-bit RTN on Gaussian and outlier vectors. On `smollm2-360m-instruct` (15 steps), uniform `Q4_G64` logit-KL eval reports `kl_mean=0.983495` (`top1_agree=66.67%`, `ppl_delta=+44.9271`), confirming small models benefit from sensitivity-aware layer protection.

### Qwen2.5-3B-Instruct (3.09B, 36 layers — Sharded SafeTensors vs GGUF on 4 GB VRAM)

<p><img src="assets/leaderboard-3b.svg" width="100%" alt="Qwen2.5-3B-Instruct Leaderboard" /></p>

### Qwen2.5-Coder-1.5B-Instruct (1.54B, 28 layers — GPU, Hybrid 18/10, CPU)

<p><img src="assets/leaderboard-1.5b.svg" width="100%" alt="Qwen2.5-Coder-1.5B-Instruct Leaderboard" /></p>

### Transport Comparison — Direct Socket vs HTTP API vs Native CLI

<p><img src="assets/transport-comparison.svg" width="100%" alt="Oktin Transport Comparison" /></p>

<details>
<summary>Raw benchmark tables (3B, 1.5B, BF16 vs Q4_G64, and v0.1.1/v0.2 upgrades)</summary>

#### Qwen2.5-3B-Instruct — GPU Full Offload (`36/0` layers, latest H2H)
| Engine | Format / Quant | Cold TTFT | Warm TTFT (Median) | Decode (Median) | Run Range | Active VRAM / RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oktin `v0.1.1`** | SafeTensors `Q4_G64` (`k8v4`) | `120.4 ms` | **`11.2 ms`** *(2.07× faster)* | **`91.41 tok/s`** | `91.36–91.42` | **`1828 MiB`** / **`290 MiB`** |
| `llama-server b13562` | GGUF `Q4_K_M` | **`71.9 ms`** | `23.2 ms` | `80.54 tok/s` | `80.02–80.67` | `2086 MiB` / `699 MiB` |
| `Ollama 0.32.5` | GGUF `Q4_K_M` | `248.4 ms` | `176.8 ms` | `69.31 tok/s` | `66.80–70.82` | `2086 MiB` / `763 MiB` |

#### Qwen2.5-Coder-1.5B-Instruct — GPU (latest H2H) / Hybrid / CPU
| Profile | Oktin `v0.1.1` (`Q4_G64`) | `llama-server b13562` (`Q4_K_M`) | `Ollama 0.32.5` (`Q4_K_M`) | `KoboldCpp 1.126.2` (`Q4_K_M`) |
| :--- | :---: | :---: | :---: | :---: |
| **GPU (`28/0`) Decode** | **`169.60 tok/s`** (`1054 MiB` / `288 MiB` RSS) | `143.06 tok/s` (`1154 MiB` / `627 MiB` RSS) | `113.56 tok/s` (`1152 MiB` / `697 MiB` RSS) | `49.08 tok/s` (`1910 MiB`) |
| **GPU (`28/0`) Cold TTFT** | `70.2 ms` | **`63.9 ms`** | `248.5 ms` | — |
| **GPU (`28/0`) Warm HTTP TTFT** | **`6.1 ms`** *(2.44× faster)* | `14.9 ms` | `166.2 ms` | `523.9 ms` |
| **Hybrid (`18/10`) Decode** | **`50.86 tok/s`** (`746 MiB`) | `43.09 tok/s` (`840 MiB`) | `39.62 tok/s` | `38.12 tok/s` (`1580 MiB`) |
| **CPU (`6 cores`) Decode** | **`20.01 tok/s`** (`892 MB RSS`) | `19.06 tok/s` | `18.12 tok/s` | `17.05 tok/s` |

#### Unquantized (`BF16`) vs Native Quantized (`Q4_G64`) on Oktin GPU
| Model | BF16 Decode / Engine VRAM | `Q4_G64` Decode / Engine VRAM | Speedup |
| :--- | :---: | :---: | :---: |
| `Qwen2.5-0.5B-Instruct` | `134.04 tok/s` / `954 MiB` | **`276.50 tok/s`** / **`274 MiB`** | `2.06x` |
| `Qwen2.5-Coder-1.5B-Instruct` | `53.88 tok/s` / `3000 MiB` | **`162.07 tok/s`** / **`838 MiB`** | `3.01x` |
| `Qwen2.5-3B-Instruct` (sharded) | *(exceeds 4 GB VRAM)* | **`90.20 tok/s`** / **`1635 MiB`** | fits 4 GB |

#### Measured Upgrades (`v0.1.1` / `v0.2` on same host, `Q4_G64`)
| Upgrade | Metric | Before (`v0.1.0`) | After | Gain |
| :--- | :--- | :---: | :---: | :---: |
| **INT4×INT8 Batched Prefill** (`M_TILE=8`) | 3B Cold TTFT | `267.1 ms` | **`149.9 ms`** | **1.78× faster (-43.9%)** |
| **INT4×INT8 Batched Prefill** (`M_TILE=8`) | 1.5B Cold TTFT | `140.5 ms` | **`80.4 ms`** | **1.75× faster (-42.8%)** |
| **Q8 KV Cache** (`--kv-quant q8`, `ctx=2048`) | 3B KV VRAM / Total | `72.0 MiB` / `1864 MiB` | **`37.1 MiB`** / **`1826 MiB`** | **-48.5% KV VRAM**, `90.49 tok/s` |
| **Persistent `.oktin` Q4 Cache** (`mmap`) | 3B Engine Load / Socket | `5536 ms` / `7475 ms` | **`1992 ms`** / **`2357 ms`** | **2.78× load / 3.17× startup** (`1563 MiB` file) |
| **Speculative Decode** (`--draft-model 0.5B`, `K=4`, opt-in) | 3B Code / Prose / VRAM | `91.09` / `91.61 tok/s` / `1864 MiB` | `66.80` / `53.52 tok/s` / `2288 MiB` | Exact parity (`35%`/`22%` accept); slower than graph default |
| **Auto-Hybrid 7B** (`Qwen2.5-7B-Instruct`, 4 shards, `--kv-quant q8`) | `20/8` Auto / `22/6` Manual | — | **`13.43 tok/s`** (`3346 MiB`, `1.2 GB` RSS) / **`15.74 tok/s`** (`3616 MiB`) | Fits 14.2 GiB BF16 7B on 4 GB GPU; `.oktin` HIT load `39.3s → 14.6s` (**2.69×**) |
| **`cp.async` Prefill** (`>= sm_80`, `M_TILE=8`, adaptive chunk) | 3B Cold TTFT (`bf16`/`q8`/`k8v4`) | `267.1 ms` | **`104.3` / `105.0` / `104.4 ms`** | **2.54×–2.56× faster**, `90.30–90.37 tok/s`, **SLO 100%** |
| **`cp.async` Prefill** (`>= sm_80`, `M_TILE=8`, adaptive chunk) | 1.5B Cold TTFT (`bf16`) | `140.5 ms` | **`60.5 ms`** | **2.32× faster** vs `v0.1.0`, **`162.13 tok/s`** median, jitter `1.09×`, **SLO 100%** |
| **Hybrid `k8v4` KV Cache** (`--kv-quant k8v4`, `ctx=2048`) | 3B KV VRAM / Total / Decode | `72.0 MiB` / `1864 MiB` / `90.06 tok/s` | **`28.1 MiB`** / **`1818–1828 MiB`** / **`90.30 tok/s`** | **-61.0% KV VRAM** (`90.26–90.35`, jitter `1.06×–1.07×`), 500-req soak `0` err / `+0.00%` RSS drift, sanity `'144'` |
| **Mid-Prefill Cancel Recovery** (`oktin-edge` watcher + adaptive chunk) | 3B `k8v4` abort @ `200 ms` | `5761.2 ms` | **`182.6–288.7 ms`** | **20.0×–31.5× faster** (includes follow-up RTT + prefill + 8-tok decode, `'144'`) |
| **Elastic Governor Coexistence** (`--mode shared` + 4-core CPU burn) | 3B `k8v4` Decode / Jitter / Power | — | **`89.75 tok/s`** / **`1.06×–1.08×`** / **`1.28–1.51 tok/s/W`** | **SLO 100%** under heavy CPU contention (`0.66–0.78 MJ/Mtok`, live hot-switch `oktin mode`) |

</details>

---

## Quick Start

### One-Command Install (Zero sudo, Python, or Docker)

**Linux (x86\_64 / ARM64 SBC) & macOS (Apple Silicon / Intel):**
```bash
curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash
```

**Windows (x86\_64 & ARM64 PowerShell):**
```powershell
irm https://raw.githubusercontent.com/oktin-labs/oktin/main/install.ps1 | iex
```

**Or build from a local checkout:**
```bash
./install.sh          # auto-detects NVIDIA GPU support on Linux; use --cpu or --cuda to override
```

### Run & Manage Models

```bash
# Inspect detected CPU SIMD, RAM, memory topology, GPU preflight (CUDA/Vulkan/Metal/ROCm), and socket health
oktin doctor

# Pull a SafeTensors model from Hugging Face (single-file or sharded)
oktin pull Qwen/Qwen2.5-3B-Instruct

# Run a one-shot prompt (auto-pulls owner/repo from Hugging Face if missing locally; defaults to Q4_G64)
oktin run Qwen/Qwen2.5-3B-Instruct "Explain Rust ownership in two concise sentences."

# Or run a locally cached model directly
oktin run qwen2.5-3b-instruct "Explain Rust ownership in two concise sentences."

# Launch the interactive terminal UI
oktin

# Inspect / manage installed and running models
oktin list
oktin ps
oktin status              # daemon ping, models, and live Elastic Governor telemetry
oktin mode dedicated      # live hot-switch: auto | shared | dedicated (zero model reload)
oktin tune --mode auto    # recommend quant tier, KV mode, and prefill settings for this host
oktin eval-kl --model qwen2.5-3b-instruct           # logit-level KL, top-1 agreement & PPL delta (BF16 vs Q4_G64)
oktin eval-kl --model qwen2.5-3b-instruct --quick   # fast 64-block weight reconstruction table
oktin launch claude       # print local config for opencode | claude | pi | hermes | openclaw
oktin trim                # reclaim KV/scratch memory without unloading weights
oktin calibrate qwen2.5-3b-instruct --dry-run
oktin stop
oktin rm --cache          # clear persistent .oktin Q4_G64 cache
```

### OpenAI & Anthropic-Compatible HTTP Gateway (`oktin-edge`)

```bash
# Terminal 1: start daemon on local Unix socket (0600, no TCP ports)
oktin serve --model qwen2.5-3b-instruct --device auto --quant q4

# Terminal 2 (local loopback only):
oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback

# Or with Bearer API key auth, rate limiting, and token metering:
oktin-edge --bind 127.0.0.1:8080 --key "sk-live-secret:acme-corp:30:1.50"

# Endpoints:
#   POST /v1/chat/completions      (OpenAI-compatible JSON + SSE streaming with mid-prefill cancel)
#   POST /v1/messages              (Anthropic Messages API compatible JSON + SSE streaming)
#   POST /v1/messages/count_tokens (Anthropic token-count heuristic endpoint)
#   POST /v1/mode                  (live Elastic Governor hot-switch: auto | shared | dedicated)
#   POST /v1/trim                  (reclaim working-set/KV memory without unloading weights)
#   GET  /health, /healthz, /ping  (readiness checks)
#   GET  /metrics                  (Prometheus text metrics, localhost-only)
curl -X POST http://127.0.0.1:8080/v1/trim
```

---

## Architecture

| Crate / Component | Purpose |
| :--- | :--- |
| `crates/oktin-hw` | Hardware auto-profiler (Linux/macOS/Windows RAM, cores, SIMD, VRAM budgets, CUDA/Vulkan/Metal/ROCm preflights, streaming planner) |
| `crates/oktin-loader` | Zero-copy `mmap` loader for SafeTensors and `.oktin`, architecture detection, persistent `.oktin` `Q4_G64` cache |
| `crates/oktin-core` | AVX-512 VNNI / AVX2+FMA / NEON CPU engine, `Q2_I64`–`Q8_G64` quant ladder & KL eval, `OktinRuntime` trait seam, speculative verifier, BPE tokenizer |
| `crates/oktin-cuda` | Optional NVIDIA GPU backend (`build.rs` auto-detect across `CUDA_HOME`/`CUDA_PATH`/`PATH`/versioned `/usr/local/cuda*`), graph replay, `cp.async` prefill, `Q8`/`K8V4` KV caches, NVRTC PTX disk-cache helper |
| `crates/oktin-kv`, `crates/oktin-ctx`, `crates/oktin-ipc` | Radix KV prefix cache, context compaction, `0600` UDS (Unix) / authenticated loopback TCP (Windows) NDJSON IPC |
| `crates/oktin-tui`, `crates/oktin-daemon`, `sidecars/oktin-edge` | Interactive `ratatui` TUI, daemon/CLI binary, OpenAI + Anthropic compatible HTTP/SSE gateway with Prometheus `/metrics` |
| `crates/oktin-rocm`, `crates/oktin-metal`, `crates/oktin-vulkan`, `backends/{rocm,metal,vulkan}` | Optional cross-platform GPU backends (AMD ROCm/HIP, Apple Silicon Metal unified memory, Vulkan 1.3 FP64-free compute) gated behind `--features rocm\|metal\|vulkan` |

---

## Roadmap & Platform Support

- **Verified in CI (5-target matrix) & Local Hardware:**
  - **Linux x86\_64:** `AVX-512 VNNI` / `AVX2+FMA`, full `Q2_I64`–`Q8_G64` ladder + QuaRot + optional `--features quant-e8p` 2-bit `E8` lattice, CUDA (`sm_75+`, QK-Norm, `Q8`/`K8V4` KV caches, per-layer cooperative prefill cancel, optional `--features nvrtc`), and live-verified **Vulkan 1.3** FP64-free compute with `VulkanResidentModel` multi-layer residual parity (`oktin-vulkan`).
  - **Runtime & Storage Wiring:** `kv_turbo` (opt-in `--kv-quant turbo`), `kv_sink` (`StreamingLLM`), `moe_cache` (`MoeExpertCache` bypassed cleanly on dense models), `flash_stream` (contiguous SSD/flash planner with `EPERM`/`EINVAL` fallback), `bitnet_158` (strict metadata gate), `.oktin` v2 header metadata (backward-compatible with v1), and `fuzz_oktin_cache` fuzz target.
  - **Linux ARM64 / SBC:** `NEON` + `dotprod` (`vdotq_s32`) Q4 kernel + runtime `fp16`/`i8mm`/`sve2` detection (Raspberry Pi 4/5, RK3588, Jetson Orin).
  - **macOS Apple Silicon:** native `aarch64` `NEON`/`dotprod` + `QoS` governor + unified-memory accounting + `oktin-metal` Objective-C Metal backend (`--features metal`, CI-checked on `macos-latest`).
  - **Windows x86\_64 & Windows 11 ARM64:** MSVC build, loopback IPC, `EcoQoS` governor, auto-detected CUDA/Vulkan in `install.ps1`.
- **Implemented & Ready for Cloud / Target Hardware Validation:**
  - **AMD ROCm / HIP (`oktin-rocm`, `--features rocm`):** wavefront-32/64 HIP kernels, `RocmResidentWeight`, and auto-detected `hipcc`/`rocminfo` build (awaiting MI300X / RDNA cloud benchmark).
  - **Apple Silicon Metal (`oktin-metal`, `--features metal`):** zero-copy `MTLResourceStorageModeShared` bridge and `MetalResidentWeight` (awaiting M1–M5 hardware benchmark).
- **Next Milestone / Seeking Contributors:**
  - Full autoregressive attention/MLP decode loops on Vulkan / ROCm / Metal to match CUDA end-to-end.
  - Continuous multi-sequence GPU batching and external Hugging Face `huggingface.js` (`local-apps.ts`) PR after `v0.1.2` release.

---

## Contributing & Security

- Contributing guidelines: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Security policy: [`SECURITY.md`](SECURITY.md)
- License: Dual-licensed under [`MIT`](LICENSE-MIT) or [`Apache-2.0`](LICENSE-APACHE).
