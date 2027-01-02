# Your Privacy (Zero Data Retention Policy)

By default, **Oktin forgets everything as soon as your answer finishes.** It does not save your prompts, does not save AI replies, does not write chat history, does not send analytics over the internet, and locks its local connection so only your user account can access it.

If you *want* faster repeated prompts or timing logs, you must turn them on yourself.

## Why Does a Local Engine Need ZDR?

By itself, local inference already keeps your prompts off external servers. ZDR in Oktin specifically governs **local disk, RAM, and HTTP gateway (`oktin-edge`) retention** — preventing silent request logs, chat histories, telemetry, `.kv` disk spill files, or cross-request prefix cache reuse by default. You can verify the active posture at any time with `oktin zdr --check --json`.

## Privacy Modes (`oktin_protocol::ZdrMode`)

| Feature | `strict` (Default) | `ephemeral` (Extra Strict) | `standard` (Opt-In) |
| :--- | :--- | :--- | :--- |
| Save memory cache to disk (`.kv`) | Blocked | Blocked | Only with `--allow-kv-spill` |
| Save timing receipts (`runs.jsonl`) | Off | Off | Only with `--allow-runs-log` (`0600`, no `/tmp` fallback) |
| Reuse prompt cache across requests | Off | Off | Only with `--allow-prefix-cache` |
| In-memory MoE routing frequencies | Off | Off | Only with `OKTIN_MOE_PREWARM_MB` |
| Log prompts or AI replies | Never | Never | Never |
| Wipe temporary memory (`zeroize_*`) | On | On + `mlock` hint | Best-effort |
| Block all downloads (`OKTIN_OFFLINE=1`) | Blocked | Blocked | Blocked |

## Technical Guarantees

- **Private local socket:** Resolved in order `OKTIN_SOCKET` → `$XDG_RUNTIME_DIR/oktin/oktin.sock` (`0700` dir) → private per-UID `$TMPDIR/oktin-<uid>/oktin.sock` (no hardcoded `/tmp/oktin.sock`). Directories are checked to reject symlinks, wrong owner UID, and open permissions (`mode & 0o077 == 0`). Socket files are bound `0600`.
- **Gateway hardening (`oktin-edge`):** Refuses to bind non-loopback addresses (`0.0.0.0`/LAN) without an API key, wipes POST request bodies automatically on drop via `ZeroizeBuf`, and enforces `Origin:` CSRF checks in `--no-auth-loopback` mode.
- **Safe structured logs (`oktin_protocol::oktin_log!`):** Writes sanitized `key=value` or JSON (`OKTIN_LOG_FORMAT=json`) to `stderr`, stripping `\r`, `\n`, and control characters (and escaping `< 0x20` in `escape_json`). Prompts, completions, API keys, token IDs, and raw request payloads are never logged at any level.

## How to Check Yourself

```bash
oktin zdr --check --json
oktin zdr --purge
cargo test --locked -p oktin-engine --test zdr_canary
```

## Honest Limits

No regular desktop app can protect against your own operating system copying RAM to disk during hibernation (without `mlock`), physical memory attacks, a cloud host inspecting a virtual machine's RAM, or a separate chat app that decides to save your messages itself.
