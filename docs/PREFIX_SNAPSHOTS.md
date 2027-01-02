# Persistent KV prefixes

Build the daemon with `cargo build -p oktin-daemon --release --features kv-ssd`.
Combine features for an accelerator build, for example `--features cuda,kv-ssd`.
The SDK transfer API is available independently. The default CLI build
keeps the existing small CPU binary budget.

Use one private daemon per trust domain. A cache scope identifies **all**
clients of that daemon across reconnects and restarts. Do not share that socket
or Edge instance across untrusted tenants. The scope is a label, not a secret.

```sh
oktin serve --model qwen3-1.7b --device cpu --quant bf16 \
  --max-model-len 8192 --max-num-seqs 2 \
  --zdr-mode standard --allow-prefix-cache --allow-kv-spill \
  --kv-cache-ssd ./private-kv --kv-cache-scope local-editor --kv-cache-ssd-mib 8192
```

The cache is disabled by default. Both permission flags and standard mode are
required. Strict and ephemeral modes reject the option before touching the
directory. Use a new directory or a private one (0700 on Unix). On Windows
use an account-private directory with restricted ACLs. Opaque KV tensors can
reveal prompt content and are **not encrypted**. Use encrypted storage when
required. Stop the daemon before running
`oktin zdr --kv-cache-ssd ./private-kv --purge`. The usual ZDR purge also
covers Oktin's standard directories. Clearing an IPC session cancels its live
work but does not erase deployment-wide saved prefixes.

## How to verify

1. Submit a prompt longer than one page and wait for the final usage report.
2. Restart the process with the same model, flags, scope and cache directory.
3. Repeat the request and compare the output and `cached_tokens`. At least
   one prompt row runs to regenerate the first logits. A different scope or
   model must have a cold first request.

The daemon fingerprints the actual model tensors once at startup. This adds
a full weight read to startup. The lookup key covers the resulting model
profile, backend layout, block geometry, private scope and exact token IDs.
Files contain versioned, checksummed state, no physical addresses or prompt
text. Invalid entries are misses. Writes use temporary files, synchronization
and rename under a process-shared lock. All scopes in a directory share the
quota (8192 MiB by default, last opener sets the limit). Reads refresh
eviction priority. Storage errors skip publication. An invalid device
transfer fails the affected execution path instead of trusting partial KV.

## Runtime support

- CPU and full CUDA resident text use the packed executor even for a single
  sequence. The existing [paged restrictions](CONTINUOUS_BATCHING.md) apply.
  CUDA keeps BF16, Q8 or K8V4 data with their scales. The default block is 16.
- ROCm uses the contiguous engine through the generic daemon path. Omit
  batching flags on this path. Metal and Vulkan use the same contiguous
  interface in applications that already construct their transformer models.
  This option does not add a new device loader to the CLI.
- Embedders bind a `SnapshotConfig` to an engine's `KvTransfer` implementation
  using a stable fingerprint of all weights and execution settings and call
  `PrefixSnapshots::prefill` on that model. A different layout must rebind.
- Only causal attention state with complete, supported serialization can
  resume. Hybrid recurrent models, independent worker processes, speculative
  paged execution and cross-backend file interchange are outside this path.

The first version writes an aligned prompt snapshot synchronously. Budget for
temporary host memory proportional to the saved prefix. A warm hit saves
prefill compute. It does not expand the active context window.

Run the process suite with `cargo test --locked -p oktin-daemon --features kv-ssd --test paged_serving`.

## Host memory tier

Discrete accelerators may retain a bounded copy of recently used snapshots
in host RAM. The budget is calculated after weight loading. The default uses
one quarter of available memory after OS reserve, up to 4096 MiB. A requested
`--kv-cache-ram-mib` limit is clamped to half the available headroom. Unknown
memory, CPU execution and detected shared memory devices skip this copy.
Use zero on any unrecognized unified-memory device. The cap covers resident
payloads, excluding transfer buffers and metadata. Disk writes still occur
on publication. The trim operation frees warm entries without deleting files.

## Incremental writes

The paged executor exports new completed pages at prefill step boundaries
after at least 1024 new tokens, then saves the aligned remainder when the
prompt finishes. Contiguous backends export a full range but only its new
suffix goes to disk. Each segment is named from the entire prefix and
records the number of bytes in the suffix. Loading walks the required
predecessors and checks each segment before restoring anything to a device.
A missing predecessor means a miss for its descendants. A shorter complete
prefix can still be used. Eviction is per file. Budget for metadata and space
for competing branches, not just one sequence.

## Cancelling a long prompt

When an explicit IPC `infer.cancel` reaches a paged request during prefill,
the owner attempts to publish the completed aligned suffix before releasing
pages. The cancellation reply acknowledges the request, not persistence.
Prompt rows from a failed forward pass, partial pages and generated tokens
are excluded. Session clearing and stream drops do not request an extra
checkpoint. This requires the same opt-in private SSD configuration.
