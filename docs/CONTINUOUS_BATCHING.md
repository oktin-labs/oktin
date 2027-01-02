# Continuous batching and PagedAttention

Start one resident text model. The same daemon serves all clients. Use a CUDA build for GPU execution or change the device to `cpu` for the CPU path.

```bash
oktin serve --model qwen3-1.7b --device gpu --quant q4 \
  --max-num-seqs 4 --max-model-len 8192 \
  --max-num-batched-tokens 512 --max-queue-depth 32
```

In another terminal, start the HTTP gateway on the same socket.

```bash
oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback
```

## Choosing capacity

| Server option | Meaning | Default |
| --- | --- | --- |
| `--max-num-seqs` | Maximum active sequences, including partially processed prompts | 1 |
| `--max-model-len` | Formatted prompt and generated tokens per sequence | 2,048 on CPU or CUDA Q4, 1,024 on CUDA BF16, bounded by the checkpoint |
| `--max-num-batched-tokens` | Total input rows per forward pass, including one row per decoding sequence | Larger of 256 and the sequence limit |
| `--max-queue-depth` | Maximum waiting requests | 32 |
| `--block-size` | Token slots per KV page | 16 |
| `--kv-cache-tokens` | Shared physical capacity, rounded down to whole pages when supplied | One full context per sequence, each rounded up to whole pages |

Any of these options enables the paged path. `--parallel` is an alias of `--max-num-seqs`. A CLI sequence limit overrides `OKTIN_MAX_CONCURRENT`. An environment value above one also enables batching. `--ctx` supplies the per-request window and retains the original execution path when used alone. Duplicate aliases are rejected. Chunked prefill is always enabled in paged mode. Use a token budget at least as large as the sequence limit and at most 65,535 on CUDA.

The example uses 32,768 physical slots. Adding `--kv-cache-tokens 16384` lets four requests of 4,096 tokens each run together, or two full-length requests. The scheduler reserves enough capacity for the entire requested continuation at admission, rounding each reservation up to a page. It assigns physical pages as tokens arrive. Requests wait in FIFO order until their reservation fits. This keeps running sequences from exhausting the pool partway through decoding. The pool must hold at least one full context and one page per configured sequence.

On CUDA the pool must fit in GPU memory alongside weights and temporary buffers. For BF16 KV, approximate cache bytes as `4 × layers × KV heads × head dimension × physical token slots`. CPU pages are allocated lazily. Lower the pool size if memory is tight. The server reports both token capacity and full-context concurrency at startup.

## Request behavior

Each step processes one token from every decoding sequence and shares the remaining rows among pending prompt chunks. New requests can join at the next step. Per-request page tables, positions, recent tokens, random generators and output channels keep sequences separate. A slow reader that fills its bounded channel loses only its own stream. Cancellation, completion and errors release or discard the affected pages. A backend failure stops the executor to avoid reusing untrusted state. Restart the daemon after a device error.

The daemon tokenizes the formatted prompt before admission. An explicit `max_tokens` must fit in the remaining context. The default output budget is capped at the remaining space. Edge returns HTTP 400 for context overflow and HTTP 503 when the queue is full, before opening a streaming response. Edge's `--max-connections` separately limits simultaneous HTTP connections.

`GET /v1/models/{id}` reports the loaded model's effective context. IPC `memory.stats` adds `max_num_seqs`, `max_model_len`, `running`, `waiting`, `peak_batch_sequences`, `free_kv_blocks`, `occupied_kv_blocks` and `total_kv_blocks`. The peak counts sequences packed into one backend step. Occupied blocks are published before a forward pass and cleared when the executor stops. Use unique active request IDs. Send targeted `session.config` on the same IPC connection as `infer.stream`. The first accepted frame is a progress event with stage `admitted`. Cancellation may arrive on another connection.

## Inference metrics

Build with `cargo build -p oktin-daemon --release --features inference-metrics`
to add per-engine counters. The `kv-ssd` feature includes them. Default builds
retain host metrics and the existing queue and memory fields. These feature
choices keep the standard CPU distribution within its size budget.

`oktin metrics --format json` and `oktin metrics --format prometheus` query the daemon's existing IPC `memory.stats` response. Add `--socket <path>` to select a different daemon. `oktin_inference_available` is zero when no compatible response is available; inference values are then omitted. Existing host metrics remain available.

The `inference` object in IPC is a process-lifetime aggregate. It counts completed requests, prompt, cached and output tokens; TTFT sample count and microseconds; decode tokens after the first token and microseconds; and speculative tokens proposed and accepted when the engine reports them. Cache hit ratio is cached prompt tokens divided by prompt tokens. Decode throughput is total decode tokens divided by total decode time, measured from the first token to generation completion and including token delivery time. TTFT includes tokenization and queue time. Speculation totals include reported rounds from requests that later cancel; request and token totals count completed requests only. Ratios without a denominator are `null` in IPC and omitted from CLI metrics.

Active and queued gauges come from the serving scheduler. KV block occupancy and capacity are reported only for paged execution; non-paged occupancy is `null`, because allocation capacity does not identify occupied blocks. A stopped paged executor reports zero occupied blocks but cannot accept new requests. Reads may observe concurrent counters between updates. If an engine is busy, `memory_snapshot_available` is false and the legacy memory-size fields may be zero; inference counters and scheduler gauges remain available without waiting for the engine lock.

These counters are held in memory only, reset on daemon restart, and do not contain prompt text, token IDs, request IDs, or per-request histories. They do not enable run receipts, disk spill, or prefix reuse in strict ZDR mode.

## Supported paths

Use a resident causal text model. CPU uses BF16 KV pages. Full GPU execution supports BF16, Q8 and K8V4 cache layouts with even head dimensions up to 256. CUDA hybrid offload, speculative decoding, linear attention, CPU Turbo KV and strict-mode CPU MoE are unsupported in this path. Writable pages are private to each request. Standard mode with `--allow-prefix-cache` shares only fully computed prefix pages between simultaneous requests on one IPC connection. An explicitly configured private SSD scope extends the same trust domain across connections. Followers wait for the leading prefill and retain shared pages until their last reader retires. Cancellation before publication releases waiting followers to compute their own prefixes. Optional [SSD snapshots](PREFIX_SNAPSHOTS.md) restore exact prefixes into fresh pages. CUDA Graph replay remains disabled for packed steps. Dedicated JSON workers such as `oktin-owl` keep their own execution paths. Use a separate daemon for non-generation workloads or image requests.

## Dedicated workers

The [optional worker primitives](../workers/continuous/README.md) accept a model callback. They include a full-width 16-sequence decode, a grouped prefill API with per-sequence valid lengths and direct page-table attention. They do not automatically change any existing worker. The Rust daemon can be built and exercised without Python, Triton or a model-specific worker.

## Verification

The process test generates a small two-layer SafeTensors model locally. It checks overlapping requests, targeted sampling settings, cancellation, page reclamation and exact context boundaries.

```bash
cargo test --locked -p oktin-backend -p oktin-core -p oktin-scheduler -p oktin-daemon -p oktin-edge
OKTIN_PAGED_TEST_DEVICE=cuda cargo test --locked -p oktin-daemon --features cuda --test paged_serving
cargo test --locked -p oktin-cuda --features cuda mixed_prefill_decode
```

For the standalone kernel test, replace `sm_110` with the compute capability of the test GPU.

```bash
nvcc -std=c++17 -O2 -arch=sm_110 crates/oktin-cuda/tests/paged_attention.cu -o /tmp/oktin-paged-test
/tmp/oktin-paged-test
```
