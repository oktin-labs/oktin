# Oktin Memory Model

Oktin accounts for every byte of model memory in four explicit buckets reported by `oktin bench --json`, `oktin inspect`, and `RunReceipt`:

| Bucket | Meaning |
| :--- | :--- |
| **`weights_mb`** | Resident model weights (after quantization, e.g. `Q4_G64` ≈ `0.531 B/param` + BF16 1D norms/biases) |
| **`kv_cache_mb`** | Allocated KV cache capacity (measured from buffer capacity so it stays visible even under `ZdrMode::Strict`, which clears KV length after each request) |
| **`scratch_mb`** | Reusable prefill/decode activation and logits scratch buffers |
| **`peak_rss_mb` / `vram_mb`** | Process peak host RSS (`VmHWM:` from `/proc/self/status` on Linux; `K32GetProcessMemoryInfo` via `kernel32` on Windows; `0` elsewhere) and total CUDA VRAM usage |

## How `mmap` Works on CPU vs GPU

- **CPU-only:** SafeTensors files are memory-mapped (`mmap`) read-only with zero format conversion. For quantized tiers (`Q4_G64`, etc.), tensors are quantized into compact resident buffers and Oktin immediately invokes page-aligned `madvise(MADV_DONTNEED)` on pages strictly contained inside each processed tensor so the OS can reclaim the original BF16/FP16 file pages.
- **NVIDIA CUDA:** GPUs cannot directly execute weights sitting in host virtual memory. On cold loads, Oktin either quantizes BF16 weights directly on the GPU via a reusable stream-0 staging buffer (`GpuQ4Quantizer`, bit-exact IEEE-754 `Q4_G64` on `sm_60+` when free VRAM clears `KvMode`-aware admission + `512 MiB` CUDA overhead + `64 MiB` staging headroom, controlled by `OKTIN_QUANT_DEVICE=auto|cpu|gpu`), or streams each tensor through a single reusable host staging buffer (`Q4UploadStaging`) without intermediate `Vec<f32>` allocations and uploads via DMA to VRAM. Large `embed_tokens`/`lm_head` staging buffers are released before layer uploads, `auto` mode frees staging VRAM and latches CPU fallback on error, and Oktin immediately issues page-aligned `MADV_DONTNEED` on consumed SafeTensors pages. Warm `.oktin` cache hits bypass quantization staging completely.
- **Hybrid CPU+GPU & Multi-GPU:** When a model exceeds one GPU's usable VRAM budget (accounting for `280 MiB` CUDA context overhead + `3%` driver allocation rounding), layers overflow cleanly to CPU RAM or split across multiple GPUs using zero-NCCL `cudaMemcpyPeerAsync` (or pinned host staging fallback).

## Quantization & KV Cache Formulas

For a model with $P_{2D}$ matmul parameters and $P_{1D}$ norm/bias parameters:

- **Weights (`Q4_G64`):** $P_{2D} \times \frac{34}{64} + P_{1D} \times 2$ bytes (`4.25 bpw` effective)
- **Weights (`Q8_G64`):** $P_{2D} \times \frac{66}{64} + P_{1D} \times 2$ bytes (`8.25 bpw` effective)
- **Weights (`BF16`):** $(P_{2D} + P_{1D}) \times 2$ bytes
- **KV cache (`q8`, `k8v4`, `turbo`, `affine8`, `affine4`):** `k8v4` uses $L \times C \times (1.5 \times d_{kv} + 8 \times H_{kv})$ bytes (for `L` layers, context `C`, KV width `d_kv`, and `H_kv` KV heads). On VRAM `< 6144 MB`, CUDA defaults to `q8` (Adaptive KV Guard, PR #44). `kv_turbo` applies FWHT-rotated `i8` KV compression on CPU; `oktin-kv` supports `Affine4`/`Affine8` with `f64` anti-overflow clamping (note: CUDA currently aliases `Affine4`/`Affine8` to symmetric `k8v4`/`q8` with an explicit runtime warning).

Use **`oktin inspect <model> [--ctx 2048] [--json]`** to estimate RAM/VRAM across all tiers from SafeTensors headers alone — without loading any weights into RAM.

## Reclaiming Memory

- `oktin trim` clears cold KV caches and shrinks reusable scratch buffers without unloading model weights.
- Use `--memory-guard <safe|balanced|aggressive|NG>` to bound cache/headroom budgets dynamically on constrained hosts.
- The Elastic Governor applies automatic pressure tiers (`L0` normal → `L1` shrink scratch → `L2` evict cold KV → `L3` throttle prefill → `L4` reject new requests) using Linux PSI and thermal sensors.

## Optional CPU MoE prewarming

For a CPU sparse-MoE model, `OKTIN_MOE_PREWARM_MB=64 oktin up --device cpu --zdr-mode standard --model <path>` enables a 64 MiB per-step budget for touching already-loaded expert weight pages. It ranks experts by routing frequency observed in RAM, so the first pass has no learned hot experts. Embedders can seed validated in-memory `(layer, expert, count)` profiles through `CpuResidentEngine::seed_moe_prewarm_profile`; the engine does not read or write profile files. Strict and ephemeral modes disable prewarming and clear routing history. Dense models bypass it.

Only whole experts that fit the budget are touched. Prewarming stops whenever the governor reports memory pressure or available RAM is below 1 GiB plus twice the configured budget; OS page granularity can add a small amount of overhead. This is a synchronous page touch, not a guarantee of higher throughput; measure with the target model and workload.

## Honest Limits

- `peak_rss_mb` reads Linux `/proc/self/status` (`VmHWM:`) or Windows `kernel32` `K32GetProcessMemoryInfo`; on other hosts it reports `0`.
- OS page cache for mapped files is controlled by the kernel and can briefly show in tools that count clean file-backed pages alongside anonymous RSS.
- Multi-GPU zero-NCCL layer-split is unit- and topology-tested in CI; real 2+ GPU hardware receipts are welcome via [Benchmark Receipts](../.github/ISSUE_TEMPLATE/benchmark_receipt.yml).
