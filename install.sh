#!/usr/bin/env bash
set -euo pipefail

# Oktin one-command installer for Linux (x86_64 / ARM64 SBC) and macOS (Apple Silicon / Intel).
# Works both from a local git checkout (`./install.sh`) and via curl:
#   curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash
#
# Zero sudo, zero Python, zero Docker.

INSTALL_DIR="${OKTIN_INSTALL_DIR:-$HOME/.local/bin}"
WITH_CUDA="${OKTIN_CUDA:-auto}"
REPO_URL="${OKTIN_REPO_URL:-https://github.com/oktin-labs/oktin.git}"
REF="${OKTIN_REF:-main}"

for arg in "$@"; do
  case "$arg" in
    --cuda) WITH_CUDA="1" ;;
    --cpu)  WITH_CUDA="0" ;;
    --help|-h)
      cat <<'USAGE'
Usage: install.sh [--cuda | --cpu]

Options:
  --cuda   Build with NVIDIA GPU support (--features cuda)
  --cpu    Build CPU-only (default on macOS and when nvcc is not detected)

Environment:
  OKTIN_INSTALL_DIR   Destination directory (default: $HOME/.local/bin)
  OKTIN_CUDA          Set to 1, 0, or auto (default: auto)
  OKTIN_REF           Git branch or tag to install when run via curl (default: main)
USAGE
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (try --help)" >&2
      exit 1
      ;;
  esac
done

if ! command -v cargo >/dev/null 2>&1; then
  echo "Error: cargo not found. Install Rust first: https://rustup.rs" >&2
  exit 1
fi

TMP_DIR=""
cleanup() {
  if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

if [[ -f "Cargo.toml" && -d "crates/oktin-daemon" ]]; then
  WORK_DIR="$(pwd)"
else
  if ! command -v git >/dev/null 2>&1; then
    echo "Error: git not found. Install git or clone oktin-labs/oktin manually." >&2
    exit 1
  fi
  TMP_DIR="$(mktemp -d)"
  echo "==> Cloning oktin ($REF)..."
  git clone --depth 1 --branch "$REF" "$REPO_URL" "$TMP_DIR/oktin" >/dev/null
  WORK_DIR="$TMP_DIR/oktin"
fi

FEATURES=()
OS_NAME="$(uname -s)"
if [[ "$WITH_CUDA" == "1" ]]; then
  FEATURES=(--features cuda)
elif [[ "$WITH_CUDA" == "auto" && "$OS_NAME" == "Linux" ]]; then
  if command -v nvcc >/dev/null 2>&1 || [[ -x /usr/local/cuda/bin/nvcc ]]; then
    FEATURES=(--features cuda)
  fi
fi

(
  cd "$WORK_DIR"
  echo "==> Building oktin ($OS_NAME/$(uname -m), ${FEATURES[*]:-CPU})..."
  cargo build --release -p oktin-daemon "${FEATURES[@]}"
  echo "==> Building oktin-edge..."
  cargo build --release -p oktin-edge

  mkdir -p "$INSTALL_DIR"
  install -m 755 target/release/oktin "$INSTALL_DIR/oktin"
  install -m 755 target/release/oktin-edge "$INSTALL_DIR/oktin-edge"
)

echo "==> Installed:"
echo "    $INSTALL_DIR/oktin"
echo "    $INSTALL_DIR/oktin-edge"

if [[ ":$PATH:" != *":$INSTALL_DIR:"* ]]; then
  echo
  echo "Note: $INSTALL_DIR is not in your PATH. Add it to your shell profile:"
  echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
fi

echo
echo "Run 'oktin doctor' to verify detected CPU SIMD, RAM, GPU, and socket health."
