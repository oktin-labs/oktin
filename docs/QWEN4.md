# Qwen4 35B-A3B and Qwen3.8 Flash Next NVFP4 on Blackwell

The CUDA build of `oktin serve` detects a local ModelOpt checkpoint with
`model_type=qwen4_moe` or `model_type=qwen4_exp`. Rust loads the indexed SafeTensors shards, validates
the layout, runs byte BPE, schedules requests and owns
the GPU allocations. The model path runs inside the daemon. The only other
process in the example is the Rust HTTP gateway.

## Build and run

Use a CUDA 13 toolkit with cuBLAS, cuBLASLt and a compatible driver. Set
`OKTIN_CUDA_ARCH=blackwell` to compile the generic Blackwell targets listed by
nvcc and include PTX. The two toolkits tested produced SM 100, 103, 110, 120
and 121 code. Each host CPU architecture needs its own build. For a smaller
local build select one target such as `sm_121`.

```sh
export OKTIN_CUDA_ARCH=blackwell
cargo build --locked --release --features cuda -p oktin-daemon -p oktin-edge --bins --examples
export MODEL=/path/to/RadixArk-Qwen4-35B-A3B-NVFP4
export SOCK="$XDG_RUNTIME_DIR/oktin-qwen4.sock"
target/release/oktin serve --device gpu --model "$MODEL" --socket "$SOCK" \
  --max-model-len 131072 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --zdr-mode standard --allow-prefix-cache --prefix-cache-single-tenant
```

In another shell with the same socket path, start Edge after the daemon reports
readiness. The `--worker` switch selects the JSON IPC protocol on this socket.
It does not launch a worker.

```sh
OKTIN_IPC_TIMEOUT_SECS=1800 target/release/oktin-edge --socket "$SOCK" \
  --worker --no-auth-loopback --bind 127.0.0.1:18888
```

Use these flags only on a trusted single-user host. For shared service, use
authenticated Edge tenants and omit `--prefix-cache-single-tenant`. Omit
all three cache-policy flags for strict operation without cross-request reuse.
Keep the socket in a private directory. Use `Qwen/Qwen4-35B-A3B` or
`RadixArk/Qwen4-35B-A3B-NVFP4` for text chat. Streaming, tokenization and
model discovery use the Edge endpoints. Tool calls, multimodal inputs, SSD
spill and speculative decoding are outside this path.

## Flash Next

Use the RadixArk Qwen3.8-Flash-Next-NVFP4 checkpoint and the same commands
with `--max-num-seqs 1` and `--max-model-len 133120`. The Flash path uses the
48-layer text model, 512 routed experts and 10 routes per token. Its ByteLevel
BPE loader reads `tokenizer.json` and recognizes the pinned text template.
Use `Qwen/Qwen3.8-Flash-Next` or `RadixArk/Qwen3.8-Flash-Next-NVFP4`.
Reasoning efforts are off, low, medium and xhigh. The tokenizer does not
normalize decomposed Unicode to NFC. For consistent comparisons, use NFC
input and verify the input hashes.

Flash Next keeps its 51.2 GB FP8 lexical table file-backed. Rust gathers
the required rows and stages them on the GPU. Keep the local checkpoint
immutable and accessible until shutdown. Use fast local storage. The
first access to a cold lexical page may stall the request. This path
runs without graph replay or vocabulary screening. The four-slot memory
estimate below applies only to 35B.

## Memory and scheduling

The default slot holds 131072 tokens including the template and generated tokens.
Use `--max-model-len 133120` for the single-client long-context benchmark
with a 131072-token input and up to 2048 tokens of output headroom.
Four slots require about 11.6 GiB for BF16 attention KV and index data alone,
in addition to weights, recurrent state, work buffers and CUDA allocations.
Allow roughly 56 GiB of device memory for this configuration, plus host and
driver headroom. Smaller Blackwell cards can run the kernels but may not fit
the full checkpoint even with fewer slots.

Equal-width rows share projections and routed experts across requests.
Decode consumes one row per active sequence before the remaining budget is
divided between prefill requests. The CPU selects the longest matching idle
slot within a tenant, breaking ties by least recent use. Each slot retains
its prompt boundary and two reusable chunk boundaries, with independent recurrent
state and logits. Exact matches can sample immediately. An edited suffix
resumes from a matching checkpoint and overwrites subsequent KV rows.
Reuse is opportunistic, in memory, and limited to the stored prompt prefix.

## Reproduce the checks

On an idle server run the following commands from the repository root.
The HTTP client needs curl. The long test also needs GNU date, Bash, awk,
diff and jq. Use a fresh output directory and a cold cache for the long test.

```sh
target/release/examples/qwen4_bench 18888 trial1
bash scripts/qwen4-long.sh http://127.0.0.1:18888 run-128k
nvcc -O3 -std=c++17 --use_fast_math -arch=sm_121 crates/oktin-cuda/tests/gdn.cu -o check-gdn
./check-gdn
nvcc -std=c++17 --use_fast_math -arch=sm_121 crates/oktin-cuda/tests/blackwell.cu -lcublasLt -o check-pair
./check-pair
```

Select the target GPU for both tests. The GDN test compares the outputs
and recurrent state after 513 tokens for 32 and 48 value heads. The
conversion test checks all 256 packed
E2M1 bytes with 127 nonnegative finite E4M3FN scales against an independent
host calculation. This isolates conversion errors from differences in
routing, activation precision and sampling.

## Precision and decode checks

The routed experts use ModelOpt input calibration and a local E4M3 scale
per 16 activations. Decode expands pairs of FP4 values to signed integer
magnitudes for DP4A. Grouped prefill uses the same activation codes in
BF16 MMA tiles of 16, 32 or 64 routes. Both use the checkpoint's packed
weights. Set `OKTIN_Q4_WEIGHT_ONLY=1` before starting the daemon to compare
against the previous weight-only expert path.

For 35B only, `OKTIN_Q4_LT=1` enables grouped native FP4 prefill for
panels of at least 512 rows when built with cuBLAS 13.4 or newer.
It uses about 1.9 GiB extra for swizzled scales. If no suitable heuristic
is available, the portable MMA path handles the panel. Weight-only mode
takes precedence. This optimization was measured on Thor.

Two independent process settings reproduce the arithmetic boundaries of
the GB10 comparison profile. Both are off by default. Set them before
starting the daemon and use a fresh cache when comparing profiles.

- `OKTIN_Q4_FUSED_SHARED=1` rounds the shared SiLU result to BF16, then
  accumulates the shared gate and residual update in FP32 through the
  last fused multiply-add.
- `OKTIN_Q4_BF16_HEAD=1` rounds the vocabulary projection to BF16 after
  FP32 accumulation. This bypasses FP32 vocabulary screening because a
  rounded tie may include a candidate outside the FP32 shortlist.

For greedy 35B decode, an INT8 estimate and bounds on the quantization error
discard vocabulary tiles that cannot contain the winner. The remaining
tiles use the original BF16 weights with FP32 scores. Only the winning
token ID returns to the host. Prompt checkpoints and non-greedy requests
always compute the full vocabulary.

Single-token 35B steps use CUDA graphs while every selected slot is in the
dense window. The graph key includes slot order. Inputs and positions are
updated on the execution stream before replay. Set `OKTIN_NO_CUDA_GRAPH=1`
to disable replay. The 2–4 slot decode path batches the history update and
recurrence on both models. It keeps a separate state pointer for each slot.

Additional opt-in settings for paired measurements follow. Restart with an
empty cache after changing any setting. None of these settings by itself
establishes parity with the archived Python worker.

| Setting | Scope | Effect |
|---|---|---|
| `OKTIN_Q4_SPARSE_GRAPH=1` | 35B | Allow graph replay across sparse positions in the same 256-group bucket. Keys include the per-slot bounds. The device masks incomplete groups. |
| `OKTIN_Q4_TILED=1` | 35B | Retain a tiled BF16 copy of the input and Z projections for up to eight rows. Adds about 1.72 GiB. |
| `OKTIN_Q4_FP8_HC=1` | Both | Use block E4M3 for the down projection and injection. Round up-projection operands in MXFP8 groups of 32 before BF16 GEMM. |
| `OKTIN_Q4_FP8_GDN_OUT=1` | 35B | Pack the GDN output projection into 128 × 128 E4M3 blocks with FP32 scales. QKVZ stays BF16. |
| `OKTIN_Q4_GDN_BF16_QK=1` | Both | Round the normalized Q and K operands to BF16 during prefill of 128 or more positions. State remains FP32. |
| `OKTIN_Q4_COMPACT_QSA=1` | Both | Diagnostic online softmax on sparse prefill of at least 512 rows. Rounds unnormalized tile weights and uses FP32 sigmoid for the output gate. This changes rounding and has regressed parallel quality on Thor in a combined profile. |

The sparse index, compact attention and block-FP8 GPU checks can be run
independently of the checkpoints.

```sh
cd crates/oktin-cuda
nvcc -O3 --use_fast_math -std=c++17 -arch=sm_121 tests/sparse_graph.cu -o check-index
nvcc -O3 --use_fast_math -std=c++17 -arch=sm_121 tests/compact_qsa.cu kernels/qwen4_qsa.cu -o check-attn
nvcc -O3 --use_fast_math -std=c++17 -arch=sm_121 tests/qwen4_fp8.cu -o check-fp8
./check-index && ./check-attn && ./check-fp8
```

Run the following test on an idle GPU with the checkpoint available.
It compares the greedy path with full-vocabulary selection after restoring
the same state, using one to four slots at different positions and crossing
the dense-to-sparse boundary.

```sh
OKTIN_QWEN4_MODEL="$MODEL" OKTIN_CUDA_ARCH=blackwell cargo test --release \
  --locked --features cuda -p oktin-daemon --bin oktin \
  greedy_decode_matches_full_vocabulary_after_restore -- --ignored
```

The standalone conversion check also covers every packed quartet of FP4
values and 65 signed activation inputs including ties and saturation.

## Sequential 128K quality matrix

Start a fresh daemon with one slot, `--max-model-len 133120`, a 4096-token
batch budget and prefix reuse enabled on a trusted loopback service.
Use a fresh output directory for each run.

```sh
bash scripts/qwen4-matrix.sh run-matrix 18888 35
# For a separate Flash Next server run
bash scripts/qwen4-matrix.sh run-flash 18888 38
```

This replays 14 synthetic requests in order, with greedy decoding and
reasoning disabled. It verifies the aggregate SHA-256 of the token arrays
before generation. The four programming requests share the long inventory
and allow 1536 output tokens each. The six retrieval checks exclude the
question about shelf 5189, which lies beyond the input cut.

The script only collects responses. To compare with the historical quality
matrix, evaluate the four programs from `answers.jsonl` in isolated,
network-free sandboxes using the original 100 cases per task (seed 74113).
Do not execute the generated code on the host. A short-prompt or
reasoning-enabled run is a different benchmark.

### Matrix release check

Have the grading harness record the SHA-256 of the exact `answers.jsonl`
it consumes and the canonical fixture digest before evaluation. Write
these as the first JSON line of the score file. Follow with four lines of
the form `["paint",2,[0,7]]` (task, count, sorted zero-based passed case IDs).
The checker verifies this binding, but still trusts the sandbox grader.
It never executes model output.

```json
{"answers_sha256":"<hex digest of answers.jsonl>","fixtures_sha256":"f02b661b3f8dce10403df648e37d7852d748f481c8ab1052fe1bade65c487dd3"}
```

```sh
bash scripts/qwen4-gate.sh agx1 35 run-matrix scores.jsonl
```

Use `agx1` or `dgx1` and `35` or `38`. The last output is a Boolean.
A nonzero exit means a failed check or invalid input. The quality score,
six exact lookups, stable inventory responses, total time, median time
for 384 generated tokens, cold inventory request and immediate repeat
must pass together on the same run. The two inventory timings include
128 output tokens. Baselines are the January 1 bench_long results from
69ccce8b with the measured worker patches. Those runs were offline.
The new series includes loopback HTTP. Keep the 1- and 4-client throughput
check separate and require it before releasing a concurrent server.

## Offline comparison with a teacher

`cargo run --release --locked -p oktin-daemon --example qwen4_compare -- REF RUN 35`
compares two directories of captured rows. Use `38` for Flash Next.
This is an offline diagnostic. The server does not write activations.
Use separate capture builds with synthetic inputs and disable graph replay.
Verify the prompt token sequence and positions before comparing any rows.

Each directory contains `000.bin` through `063.bin`. Row 0 is the prompt's
last position. For row i > 0, feed the teacher's token i − 1 to both models
even when their predictions differ. REF also contains `answer.ids`, a JSON
array of the 64 teacher predictions. The comparator checks these against
the full reference logits.

Each file contains contiguous little-endian BF16 arrays in this order.
Use L = 40, H = 2048, V = 4096, E = 256 for 35B and L = 48, H = 2560,
V = 6144, E = 512 for Flash Next. G = 3L/4 skips the full-attention layers.

| Boundary | Shape |
|---|---|
| Attention residual | L × 4H |
| Attention input | L × H |
| QKV followed by Z | G × (4H + V) |
| GDN output projection input and output | G × V, G × H |
| Attention output | L × H |
| MLP residual and input | L × 4H, L × H |
| Router and MLP output | L × E, L × H |
| Final residual, head input, logits | 4H, H, 248320 |

RUN may append 248320 little-endian FP32 scores per row. The comparator
writes layer metrics, per-position predictions and summaries in RUN.
Report ties at the expert cutoff separately. The canonical tie order cannot
identify the original backend's selection among tied experts.
For isolated replay, interpret only the operations whose inputs were
explicitly replaced with the reference tensors. Injecting one row does
not reproduce an entire recurrent state or KV history.
