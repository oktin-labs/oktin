#!/usr/bin/env bash
set -euo pipefail

# Oktin zero-friction installer (Linux x86_64)
# Installs `oktin` and `oktin-edge` into ${OKTIN_INSTALL_DIR:-$HOME/.local/bin}
# without sudo, Python, Docker, or wrapper runtimes.

INSTALL_DIR="${OKTIN_INSTALL_DIR:-$HOME/.local/bin}"
WITH_CUDA="${OKTIN_CUDA:-auto}"

for arg in "$@"; do
  case "$arg" in
    --cuda) WITH_CUDA="1" ;;
    --cpu)  WITH_CUDA="0" ;;
    --help|-h)
      cat <<'USAGE'
Usage: ./install.sh [--cuda | --cpu]

Options:
  --cuda   Build with NVIDIA GPU support (--features cuda)
  --cpu    Build CPU-only (default when nvcc is not detected)

Environment:
  OKTIN_INSTALL_DIR   Destination directory (default: $HOME/.local/bin)
  OKTIN_CUDA          Set to 1, 0, or auto (default: auto)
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
  echo "Error: cargo not found. Install Rust via https://rustup.rs and re-run ./install.sh" >&2
  exit 1
fi

FEATURES=()
if [[ "$WITH_CUDA" == "1" ]]; then
  FEATURES=(--features cuda)
elif [[ "$WITH_CUDA" == "auto" ]]; then
  if command -v nvcc >/dev/null 2>&1 || [[ -x /usr/local/cuda/bin/nvcc ]]; then
    FEATURES=(--features cuda)
  fi
fi

echo "==> Building oktin (${FEATURES[*]:-CPU})..."
cargo build --release -p oktin-daemon "${FEATURES[@]}"
echo "==> Building oktin-edge..."
cargo build --release -p oktin-edge

mkdir -p "$INSTALL_DIR"
install -m 755 target/release/oktin "$INSTALL_DIR/oktin"
install -m 755 target/release/oktin-edge "$INSTALL_DIR/oktin-edge"

echo "==> Installed:"
echo "    $INSTALL_DIR/oktin"
echo "    $INSTALL_DIR/oktin-edge"

if [[ ":$PATH:" != *":$INSTALL_DIR:"* ]]; then
  echo
  echo "Note: $INSTALL_DIR is not in your PATH. Add it with:"
  echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
fi

echo
echo "Run 'oktin doctor' to verify detected CPU SIMD, RAM, GPU, and socket health."
