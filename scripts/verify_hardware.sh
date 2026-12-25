#!/usr/bin/env bash
# Collect a sanitized, copy-paste-ready Oktin hardware verification receipt.
#
# Usage:
#   ./scripts/verify_hardware.sh [options]
#
# Options:
#   --model <name|path>   Model name or path to benchmark (env: OKTIN_BENCH_MODEL)
#   --device <mode>       auto | gpu | cpu | hybrid (default: auto, env: OKTIN_BENCH_DEVICE)
#   --quant <tier>        q4 | bf16 (default: q4, env: OKTIN_BENCH_QUANT)
#   --runs <n>            Number of measured bench iterations (default: 3)
#   --bin <path>          Path to oktin binary (default: oktin in PATH or ./target/*/oktin)
#   --out <file>          Also write the JSON summary to <file>
#   -h, --help            Show this help
#
# Privacy: strips $USER, $HOME paths, and hostnames. Never passes or prints prompt text.
set -euo pipefail

MODEL="${OKTIN_BENCH_MODEL:-}"
DEVICE="${OKTIN_BENCH_DEVICE:-auto}"
QUANT="${OKTIN_BENCH_QUANT:-q4}"
RUNS=3
OKTIN_BIN=""
OUT_FILE=""

print_help() {
  cat <<'EOF'
Usage: ./scripts/verify_hardware.sh [options]

Options:
  --model <name|path>   Model name or path for 'oktin bench' (or env OKTIN_BENCH_MODEL)
  --device <mode>       auto | gpu | cpu | hybrid (default: auto)
  --quant <tier>        q4 | bf16 (default: q4)
  --runs <n>            Measured iterations for 'oktin bench' (default: 3)
  --bin <path>          Override path to oktin binary
  --out <file>          Write JSON summary to <file> in addition to stdout
  -h, --help            Show this help

Checks executed (verified against cli/help.rs):
  - oktin doctor --reprobe --json (fallback: --json / --reprobe / doctor)
  - oktin zdr --check --json
  - oktin parity --all-backends
  - oktin bench --model <name> --device <mode> --quant <tier> --runs <n> --json
    (skipped cleanly when neither --model nor OKTIN_BENCH_MODEL is set)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      [[ $# -ge 2 ]] || { echo "error: --model requires a value" >&2; exit 2; }
      MODEL="$2"
      shift 2
      ;;
    --device)
      [[ $# -ge 2 ]] || { echo "error: --device requires a value" >&2; exit 2; }
      DEVICE="$2"
      shift 2
      ;;
    --quant)
      [[ $# -ge 2 ]] || { echo "error: --quant requires a value" >&2; exit 2; }
      QUANT="$2"
      shift 2
      ;;
    --runs)
      [[ $# -ge 2 ]] || { echo "error: --runs requires a value" >&2; exit 2; }
      RUNS="$2"
      shift 2
      ;;
    --bin)
      [[ $# -ge 2 ]] || { echo "error: --bin requires a value" >&2; exit 2; }
      OKTIN_BIN="$2"
      shift 2
      ;;
    --out)
      [[ $# -ge 2 ]] || { echo "error: --out requires a value" >&2; exit 2; }
      OUT_FILE="$2"
      shift 2
      ;;
    -h|--help)
      print_help
      exit 0
      ;;
    *)
      echo "error: unknown option '$1' (run with --help)" >&2
      exit 2
      ;;
  esac
done

if ! [[ "$RUNS" =~ ^[0-9]+$ ]] || [[ "$RUNS" -lt 1 ]]; then
  echo "error: --runs must be a positive integer" >&2
  exit 2
fi

if [[ -z "$OKTIN_BIN" ]]; then
  if command -v oktin >/dev/null 2>&1; then
    OKTIN_BIN="$(command -v oktin)"
  elif [[ -x "./target/release/oktin" ]]; then
    OKTIN_BIN="./target/release/oktin"
  elif [[ -x "./target/debug/oktin" ]]; then
    OKTIN_BIN="./target/debug/oktin"
  else
    echo "error: oktin binary not found (install it, build with cargo, or pass --bin <path>)" >&2
    exit 1
  fi
fi

if [[ ! -x "$OKTIN_BIN" ]]; then
  echo "error: '$OKTIN_BIN' is not executable" >&2
  exit 1
fi

HOST_NAME="$(hostname 2>/dev/null || uname -n 2>/dev/null || true)"
USER_NAME="${USER:-$(id -un 2>/dev/null || true)}"
HOME_DIR="${HOME:-}"
OS_NAME="$(uname -s 2>/dev/null || echo unknown)"
ARCH_NAME="$(uname -m 2>/dev/null || echo unknown)"

# Sanitize text so hostnames, usernames, $HOME paths, and any prompt fields never leak.
sanitize() {
  local s="$1"
  if [[ -n "$HOME_DIR" ]]; then
    s="${s//"$HOME_DIR"/~}"
  fi
  if [[ -n "$USER_NAME" ]]; then
    s="${s//"$USER_NAME"/<user>}"
  fi
  if [[ -n "$HOST_NAME" ]]; then
    s="${s//"$HOST_NAME"/<host>}"
  fi
  # Redact common /home/<name>, /Users/<name>, Windows C:\Users\<name> paths, and token prefixes.
  s="$(printf '%s' "$s" | sed -E -e 's|/home/[^/[:space:]"]+|/home/<user>|g' -e 's|/Users/[^/[:space:]"]+|/Users/<user>|g' -e 's#[A-Za-z]:\\Users\\[^\\[:space:]"]+#C:\\Users\\<user>#g' -e 's#\b(sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}|gh[pousr]_[A-Za-z0-9]{8,})\b#<redacted>#g')"
  printf '%s' "$s"
}

# Pure-bash JSON string escaper (zero external dependencies).
json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\n'/\\n}"
  s="${s//$'\r'/\\r}"
  s="${s//$'\t'/\\t}"
  printf '"%s"' "$s"
}

# Check whether a string looks like a single JSON object.
is_json_object() {
  local trimmed
  trimmed="$(printf '%s' "$1" | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//')"
  [[ "$trimmed" == \{*\} ]]
}

OKTIN_VERSION_RAW="$("$OKTIN_BIN" --version 2>&1 || true)"
OKTIN_VERSION="$(sanitize "$OKTIN_VERSION_RAW")"

# 1. Hardware doctor (prefer --reprobe --json, fallback to --json / --reprobe / plain).
set +e
DOCTOR_CMD_DISPLAY="oktin doctor --reprobe --json"
DOCTOR_RAW="$("$OKTIN_BIN" doctor --reprobe --json 2>&1)"
DOCTOR_EXIT=$?
if [[ "$DOCTOR_EXIT" -ne 0 ]]; then
  for candidate in "doctor --json" "doctor --reprobe" "doctor"; do
    # shellcheck disable=SC2086
    DOCTOR_FALLBACK_RAW="$("$OKTIN_BIN" $candidate 2>&1)"
    DOCTOR_FALLBACK_EXIT=$?
    if [[ "$DOCTOR_FALLBACK_EXIT" -eq 0 ]]; then
      DOCTOR_RAW="$DOCTOR_FALLBACK_RAW"
      DOCTOR_EXIT=0
      DOCTOR_CMD_DISPLAY="oktin ${candidate}"
      break
    fi
  done
fi
set -e
DOCTOR_OUT="$(sanitize "$DOCTOR_RAW")"
DOCTOR_LAST_LINE="$(printf '%s\n' "$DOCTOR_OUT" | tail -n 1)"
if is_json_object "$DOCTOR_OUT"; then
  DOCTOR_JSON="$DOCTOR_OUT"
elif is_json_object "$DOCTOR_LAST_LINE"; then
  DOCTOR_JSON="$DOCTOR_LAST_LINE"
else
  DOCTOR_JSON="$(json_escape "$DOCTOR_OUT")"
fi

# 2. Zero Data Retention posture check ('oktin zdr --check --json').
set +e
ZDR_RAW="$("$OKTIN_BIN" zdr --check --json 2>&1)"
ZDR_EXIT=$?
set -e
ZDR_OUT="$(sanitize "$ZDR_RAW")"
if is_json_object "$ZDR_OUT"; then
  ZDR_JSON="$ZDR_OUT"
else
  ZDR_JSON="$(json_escape "$ZDR_OUT")"
fi

# 3. 18-op Canonical Parity Oracle ('oktin parity --all-backends'; text output).
set +e
PARITY_RAW="$("$OKTIN_BIN" parity --all-backends 2>&1)"
PARITY_EXIT=$?
set -e
PARITY_OUT="$(sanitize "$PARITY_RAW")"

# 4. Reproducible TTFT / decode TPS benchmark (only when --model or OKTIN_BENCH_MODEL is set).
BENCH_STATUS="skipped"
BENCH_NOTE="skipped: pass --model <name> or set OKTIN_BENCH_MODEL to run oktin bench"
BENCH_EXIT=0
BENCH_OUT=""
BENCH_JSON="null"
BENCH_CMD_DISPLAY="skipped (no --model / OKTIN_BENCH_MODEL)"

if [[ -n "$MODEL" ]]; then
  SAFE_MODEL="$(sanitize "$MODEL")"
  BENCH_CMD_DISPLAY="oktin bench --model ${SAFE_MODEL} --device ${DEVICE} --quant ${QUANT} --runs ${RUNS} --json"
  set +e
  BENCH_RAW="$("$OKTIN_BIN" bench --model "$MODEL" --device "$DEVICE" --quant "$QUANT" --runs "$RUNS" --json 2>&1)"
  BENCH_EXIT=$?
  set -e
  BENCH_OUT="$(sanitize "$BENCH_RAW")"
  if [[ "$BENCH_EXIT" -eq 0 ]] && is_json_object "$BENCH_OUT"; then
    BENCH_STATUS="ran"
    BENCH_NOTE="completed ${RUNS} measured run(s)"
    BENCH_JSON="$BENCH_OUT"
  elif [[ "$BENCH_EXIT" -eq 0 ]]; then
    BENCH_STATUS="ran"
    BENCH_NOTE="completed (non-JSON output)"
    BENCH_JSON="$(json_escape "$BENCH_OUT")"
  else
    BENCH_STATUS="failed"
    BENCH_NOTE="oktin bench exited with code ${BENCH_EXIT}"
    BENCH_JSON="$(json_escape "$BENCH_OUT")"
  fi
fi

# Emit JSON summary.
JSON_SUMMARY="$(cat <<EOF
{
  "schema": "oktin.hardware_receipt.v1",
  "oktin_version": $(json_escape "$OKTIN_VERSION"),
  "os": $(json_escape "$OS_NAME"),
  "arch": $(json_escape "$ARCH_NAME"),
  "sanitized": true,
  "doctor": {
    "exit_code": ${DOCTOR_EXIT},
    "command": $(json_escape "$DOCTOR_CMD_DISPLAY"),
    "result": ${DOCTOR_JSON},
    "output": $(json_escape "$DOCTOR_OUT")
  },
  "zdr": {
    "exit_code": ${ZDR_EXIT},
    "result": ${ZDR_JSON}
  },
  "parity": {
    "exit_code": ${PARITY_EXIT},
    "output": $(json_escape "$PARITY_OUT")
  },
  "bench": {
    "status": $(json_escape "$BENCH_STATUS"),
    "exit_code": ${BENCH_EXIT},
    "note": $(json_escape "$BENCH_NOTE"),
    "command": $(json_escape "$BENCH_CMD_DISPLAY"),
    "result": ${BENCH_JSON}
  }
}
EOF
)"

if [[ -n "$OUT_FILE" ]]; then
  printf '%s\n' "$JSON_SUMMARY" > "$OUT_FILE"
fi

echo "=== Oktin Hardware Receipt (JSON) ==="
printf '%s\n' "$JSON_SUMMARY"
echo ""
echo "=== Oktin Hardware Receipt (Markdown — copy into benchmark_receipt issue) ==="
cat <<EOF
### Hardware Receipt

- **Oktin:** \`${OKTIN_VERSION}\`
- **OS / Arch:** \`${OS_NAME} / ${ARCH_NAME}\`
- **Bench:** \`${BENCH_STATUS}\` (${BENCH_NOTE})
- **Command:** \`${BENCH_CMD_DISPLAY}\`

#### \`${DOCTOR_CMD_DISPLAY}\` (exit ${DOCTOR_EXIT})
\`\`\`text
${DOCTOR_OUT}
\`\`\`

#### \`oktin zdr --check --json\` (exit ${ZDR_EXIT})
\`\`\`json
${ZDR_OUT}
\`\`\`

#### \`oktin parity --all-backends\` (exit ${PARITY_EXIT})
\`\`\`text
${PARITY_OUT}
\`\`\`

#### \`oktin bench\` (${BENCH_STATUS}, exit ${BENCH_EXIT})
\`\`\`text
${BENCH_OUT:-${BENCH_NOTE}}
\`\`\`
EOF

if [[ "$DOCTOR_EXIT" -ne 0 || "$ZDR_EXIT" -ne 0 || "$PARITY_EXIT" -ne 0 ]]; then
  exit 1
fi
if [[ "$BENCH_STATUS" == "failed" ]]; then
  exit 1
fi
