pub fn print_usage() {
    println!(
        "Large language model runner — clean-slate, non-GGUF, zero-bloat (Oktin v{})\n\n\
         Usage:\n\
           oktin [command]\n\n\
         Available Commands:\n\
           serve | up    Start oktin daemon (CPU, GPU, or Hybrid)\n\
           run           Run a model (auto-detects best device, defaults to Q4)\n\
           embed         Compute dense text embeddings (mean | cls | last | weighted_mean)\n\
           rerank        Rank documents against a query by relevance score\n\
           classify      Classify text or compute reward score\n\
           pull          Pull a SafeTensors model from Hugging Face (single or sharded)\n\
           list | ls     List models\n\
           ps            List running models\n\
           show          Show information for a model\n\
           inspect       Header-only compatibility & RAM/VRAM inspection (zero weight load)\n\
           stop | unload Stop a running model and release RAM/VRAM\n\
           rm            Remove a model (or --cache to clear .oktin Q4 cache)\n\
           trim          Reclaim daemon KV/scratch memory without unloading weights\n\
           mode          Hot-switch governor mode (auto | shared | dedicated)\n\
           tune          Recommend quant tier, KV mode, and layer split for this host\n\
           eval-kl       Report per-tier quantization RMSE/KL drift on the ladder\n\
           launch        Print local agent config (opencode|claude|pi|hermes|openclaw)\n\
           calibrate     Probe & cache optimal GPU/CPU split and KV settings\n\
           doctor        Check CPU SIMD, RAM, GPU VRAM, and socket health\n\
           profile       Show hardware profile and memory budgets\n\
           status        Check daemon ping and loaded models\n\
           runs          Show recent stateless run telemetry (runs.jsonl)\n\
           parity        Run 18-op cross-backend Parity Oracle self-check\n\
           bench         Run reproducible TTFT / decode TPS benchmark receipt\n\
           zdr           Audit or purge Zero Data Retention posture\n\
           health        Check daemon readiness (exit 0/1)\n\
           monitor | top Lightweight live host & daemon telemetry\n\
           metrics       Export Prometheus or JSON metrics\n\
           cache         Inspect, verify, or clean local caches\n\
           schema        Print JSON Schema for oktin-protocol types\n\
           help          Help about any command\n\n\
         Flags:\n\
           --speculative <mode> Choose off | ngram | draft for a new daemon (OKTIN_SPECULATIVE)\n\
           -v, --version Show version for oktin\n\
           -h, --help    Show help (use 'oktin <command> --help' for command details)",
        oktin_daemon::DISPLAY_VERSION
    );
}

pub fn print_command_help(cmd: &str) -> bool {
    let text = match cmd {
        "serve" | "up" => {
            "Start the oktin headless inference daemon.\n\n\
             Usage:\n  oktin serve [flags]\n  oktin up [flags]\n\n\
             Flags:\n\
               --model <path>         Model file or directory (.safetensors / .oktin)\n\
               --device <mode>        Device mode: auto | cpu | gpu | hybrid (default: cpu)\n\
               --quant <tier>         Quantization: bf16 | auto | q8 | q6 | q5 | q4 | q4_i64 | q3 | q2\n\
               --ctx <n>              Context window length (default: 2048 for q4/CPU, 1024 for CUDA bf16)\n\
               --kv-quant <mode>      KV cache mode: bf16 | q8 | k8v4 | turbo\n\
               --gpu-layers <n>       Number of transformer layers offloaded to GPU (hybrid)\n\
               --parallel <n>         Alias of --max-num-seqs\n\
               --max-num-seqs <n>     Continuous batching, limit live sequences (default: 1)\n\
               --max-model-len <n>    Paged context per request, prompt + output (alias: --ctx)\n\
               --max-num-batched-tokens <n>  Mixed step budget, at least max-num-seqs (default: 256 or more)\n\
               --kv-cache-ssd <dir>   Save KV prefixes (build with --features kv-ssd)\n\
               --kv-cache-ssd-mib <n> Total disk limit in MiB (default 8192)\n\
               --kv-cache-ram-mib <n> Host prefix budget (auto on discrete GPUs, 0 to disable)\n\
               --kv-cache-scope <id>  Private single-tenant deployment ID, required for SSD\n\
               --kv-cache-tokens <n>  Shared pool in tokens (default: one rounded context per sequence)\n\
               --block-size <n>       Tokens per physical KV block (default: 16)\n\
               --max-queue-depth <n>  Waiting requests (default: 32)\n\
               --mode <governor>      Governor mode: auto | shared | dedicated\n\
               --speculative <mode>   off | ngram | draft (overrides OKTIN_SPECULATIVE)\n\
               --draft-model <path>   Required for explicit draft mode (CUDA only)\n\
               --speculative-k <n>    Draft lookahead token count (1-8, default: 4)\n\
               --speculative-adaptive  Tune lookahead from per-request measured throughput\n\
               --speculative-ngram    Opt-in suffix n-gram self-speculation (greedy only)\n\
               --shed-noise           Opt-in pre-tokenize noise shedding\n\
               --socket <path>        Override Unix domain socket / IPC endpoint\n\
               --no-cache             Disable .oktin Q4 mmap cache\n\
               --verify-cache         Verify full payload FNV-1a checksum on .oktin open\n\
               --zdr-mode <mode>      ZDR policy: strict | ephemeral | standard (default: strict)\n\
               --allow-kv-spill       Permit disk .kv spill (standard mode only)\n\
               --allow-runs-log       Permit runs.jsonl receipt log (standard mode only)\n\
               --allow-prefix-cache   Permit cross-request prefix cache (standard mode only)\n\
               --no-telemetry         Force runs.jsonl telemetry off\n\
               -h, --help             Show this help"
        }
        "run" => {
            "Run inference on a model (auto-spawns daemon if needed; auto-pulls HF repo).\n\n\
             Usage:\n  oktin run <model> [prompt] [flags]\n\n\
             Flags:\n\
               --cpu | --gpu | --hybrid | --auto   Select execution device\n\
               --device <mode>                     Explicit device mode\n\
               --q4 | --bf16                       Select weight precision (default: --q4)\n\
               --quant <tier>                      Explicit quantization tier\n\
               --ctx <n>                           Context window length (default: 2048 for q4/CPU, 1024 for CUDA bf16)\n\
               -q, --quiet                         Print pure generated text only (for pipes/bots)\n\
               --json-stream                       Emit NDJSON events per line (for bots/scripts)\n\
               --system <prompt>                   Optional system prompt\n\
               --devices <0,1>                     Comma-separated GPU device IDs (multi-GPU)\n\
               --gpu-split <auto|50,50>            Layer split ratio across GPUs\n\
               --socket <path>                     Override IPC socket path\n\
               --verify-cache                      Verify full .oktin checksum on open\n\
               --speculative <mode>                off | ngram | draft for a new daemon (overrides OKTIN_SPECULATIVE)\n\
               --draft-model <path>                Required for explicit draft mode (CUDA only)\n\
               --speculative-k <n>                 Draft lookahead (1-8, default: 4)\n\
               --speculative-adaptive              Tune lookahead from per-request measured throughput\n\
               --speculative-ngram                 Opt-in suffix n-gram self-speculation (greedy only)\n\
               --shed-noise                        Opt-in pre-tokenize noise shedding\n\
               --zdr-mode <mode>                   ZDR policy: strict | ephemeral | standard\n\
               --allow-kv-spill                    Permit disk .kv spill (standard mode only)\n\
               --allow-runs-log                    Permit runs.jsonl receipt log (standard mode only)\n\
               --allow-prefix-cache                Permit cross-request prefix cache (standard mode only)\n\
               --no-telemetry                      Force runs.jsonl telemetry off\n\
               -h, --help                          Show this help"
        }
        "pull" => {
            "Pull a SafeTensors model from Hugging Face Hub (single or sharded).\n\n\
             Usage:\n  oktin pull <owner/repo> [--revision <rev>]\n\n\
             Flags:\n\
               -h, --help   Show this help"
        }
        "list" | "ls" => {
            "List locally installed models in ~/.local/share/oktin/models/.\n\n\
             Usage:\n  oktin list\n  oktin ls\n\n\
             Flags:\n\
               -h, --help   Show this help"
        }
        "ps" => {
            "List models currently loaded in the running daemon.\n\n\
             Usage:\n  oktin ps [--socket <path>]\n\n\
             Flags:\n\
               --socket <path>   Override IPC socket path\n\
               -h, --help        Show this help"
        }
        "show" => {
            "Show metadata, format, and size information for an installed model.\n\n\
             Usage:\n  oktin show <model>\n\n\
             Flags:\n\
               -h, --help   Show this help"
        }
        "stop" | "unload" => {
            "Stop the running oktin daemon and release all RAM/VRAM.\n\n\
             Usage:\n  oktin stop [--socket <path>]\n  oktin unload [--socket <path>]\n\n\
             Flags:\n\
               --socket <path>   Override IPC socket path\n\
               -h, --help        Show this help"
        }
        "rm" => {
            "Remove an installed model or clear its .oktin Q4 cache.\n\n\
             Usage:\n  oktin rm <model> [--cache]\n\n\
             Flags:\n\
               --cache      Only remove cached .oktin Q4 files\n\
               -h, --help   Show this help"
        }
        "trim" => {
            "Reclaim daemon KV/scratch memory without unloading model weights.\n\n\
             Usage:\n  oktin trim [--socket <path>]\n\n\
             Flags:\n\
               --socket <path>   Override IPC socket path\n\
               -h, --help        Show this help"
        }
        "mode" => {
            "Inspect or hot-switch the Elastic Governor mode on a running daemon.\n\n\
             Usage:\n  oktin mode [auto|shared|dedicated] [--socket <path>]\n\n\
             Flags:\n\
               --socket <path>   Override IPC socket path\n\
               -h, --help        Show this help"
        }
        "tune" => {
            "Recommend quantization tier, KV mode, and GPU/CPU layer split for this host.\n\n\
             Usage:\n  oktin tune [model] [--mode <auto|shared|dedicated>] [--json]\n\n\
             Flags:\n\
               --mode <governor>   Governor mode (auto | shared | dedicated)\n\
               --json              Emit machine-readable JSON\n\
               -h, --help          Show this help"
        }
        "eval-kl" => {
            "Report per-tier quantization RMSE, SQNR, and logit-KL drift.\n\n\
             Usage:\n  oktin eval-kl [--model <name|path>] [--quarot] [--quick] [--json]\n\n\
             Flags:\n\
               --model <name|path>   Evaluate live model logit-KL / PPL drift\n\
               --quarot              Apply QuaRot Walsh-Hadamard rotation\n\
               --quick               Fast 64-block weight reconstruction table\n\
               --json                Emit machine-readable JSON\n\
               -h, --help            Show this help"
        }
        "launch" => {
            "Print environment configuration to connect external agents/clients to oktin-edge.\n\n\
             Usage:\n  oktin launch <opencode|claude|pi|hermes|openclaw> [--url <http://127.0.0.1:8080>]\n\n\
             Flags:\n\
               --url <url>   Gateway base URL (default: http://127.0.0.1:8080)\n\
               -h, --help    Show this help"
        }
        "calibrate" => {
            "Probe and cache optimal GPU/CPU layer split and KV quantization settings.\n\n\
             Usage:\n  oktin calibrate [--kv-quant <bf16|q8|k8v4|turbo>] [--dry-run]\n\n\
             Flags:\n\
               --kv-quant <mode>   Target KV cache quantization mode\n\
               --dry-run           Print calibration plan without writing cache\n\
               -h, --help          Show this help"
        }
        "doctor" => {
            "Check CPU SIMD, system RAM, GPU VRAM, CUDA/Vulkan availability, and socket health.\n\n\
             Usage:\n  oktin doctor [--reprobe]\n\n\
             Flags:\n\
               --reprobe    Re-run bounded hardware bandwidth micro-probe and refresh cache\n\
               -h, --help   Show this help"
        }
        "profile" => {
            "Show hardware profile, SIMD features, and memory budgets.\n\n\
             Usage:\n  oktin profile\n\n\
             Flags:\n\
               -h, --help   Show this help"
        }
        "status" => {
            "Check daemon ping, governor state, and loaded models.\n\n\
             Usage:\n  oktin status [--socket <path>]\n\n\
             Flags:\n\
               --socket <path>   Override IPC socket path\n\
               -h, --help        Show this help"
        }
        "runs" => {
            "Show recent stateless run telemetry receipts from runs.jsonl.\n\n\
             Usage:\n  oktin runs [--limit <n>]\n\n\
             Flags:\n\
               --limit <n>   Number of recent entries to print (default: 20)\n\
               -h, --help    Show this help"
        }
        "parity" => {
            "Run the deterministic 18-op Parity Oracle self-check across canonical ops.\n\n\
             Usage:\n  oktin parity [--all-backends]\n\n\
             Flags:\n\
               --all-backends   Report parity status across compiled backends\n\
               -h, --help       Show this help"
        }
        "zdr" => {
            "Audit or purge Zero Data Retention (ZDR) posture and leftover .kv/runs files.\n\n\
             Usage:\n  oktin zdr [--check] [--purge] [--json]\n\n\
             Flags:\n\
               --check    Report active ZDR policy and leftover files (default)\n\
               --purge    Delete leftover .kv and runs.jsonl files\n\
               --json     Emit machine-readable JSON\n\
               -h, --help Show this help"
        }
        "health" => {
            "Check daemon socket readiness (exit 0 when ready, 1 otherwise).\n\n\
             Usage:\n  oktin health [--wait] [--timeout <secs>] [--socket <path>] [--json]\n\n\
             Flags:\n\
               --wait            Wait until socket becomes ready or times out\n\
               --timeout <secs>  Wait timeout in seconds (default: 10)\n\
               --socket <path>   Override IPC socket path\n\
               --json            Emit machine-readable JSON\n\
               -h, --help        Show this help"
        }
        "monitor" | "top" => {
            "Lightweight headless stream of host/daemon memory, PSI, thermal, and trim level.\n\n\
             Usage:\n  oktin monitor [--interval <ms>] [--once] [--json]\n\n\
             Flags:\n\
               --interval <ms>   Sample interval in milliseconds (default: 1000)\n\
               --once            Print a single snapshot and exit\n\
               --json            Emit machine-readable NDJSON\n\
               -h, --help        Show this help"
        }
        "metrics" => {
            "Export stateless runtime metrics in Prometheus or JSON format.\n\n\
             Usage:\n  oktin metrics [--format <prometheus|json>] [--socket <path>]\n\n\
             Flags:\n\
               --format <fmt>   Output format (prometheus | json, default: prometheus)\n\
               --socket <path>  Daemon socket (default: standard socket)\n\
               -h, --help       Show this help"
        }
        "cache" => {
            "Inspect, verify, or clean local Oktin cache files (weights, PTX, hw_profile).\n\n\
             Usage:\n  oktin cache <ls|info|verify|clean>\n\n\
             Flags:\n\
               -h, --help   Show this help"
        }
        "schema" => {
            "Print JSON Schema for core oktin-protocol types (kv_mode, zdr_mode, error_code).\n\n\
             Usage:\n  oktin schema\n\n\
             Flags:\n\
               -h, --help   Show this help"
        }
        "bench" => {
            "Run a reproducible inference benchmark measuring TTFT and TTFT-excluded decode TPS.\n\n\
             Usage:\n  oktin bench --model <name> [flags]\n\n\
             Flags:\n\
               --model <name>      Model name or path (required)\n\
               --device <mode>     auto | gpu | cpu | hybrid (default: auto)\n\
               --quant <tier>      q4 | bf16 (default: q4)\n\
               --kv-quant <mode>   bf16 | q8 | k8v4 | turbo\n\
               --speculative <mode> off | ngram | draft for a new daemon (overrides OKTIN_SPECULATIVE)\n\
               --draft-model <path> Required for explicit draft mode (CUDA only)\n\
               --speculative-k <n> Draft lookahead (1-8, default: 4)\n\
               --speculative-adaptive Tune lookahead from per-request measured throughput\n\
               --max-tokens <n>    Max generated tokens per run (1..=2048)\n\
               --ctx <n>           Context window length (default: 2048 for q4/CPU, 1024 for CUDA bf16)\n\
               --runs <n>          Number of measured iterations (default: 1)\n\
               --prompt <text>     Custom benchmark prompt\n\
               --shed-noise        Opt-in pre-tokenize noise shedding\n\
               --socket <path>     Override IPC socket path\n\
               --json              Emit machine-readable JSON receipt\n\
               -h, --help          Show this help"
        }
        _ => return false,
    };
    println!("{text}");
    true
}
