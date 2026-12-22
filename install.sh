#!/usr/bin/env bash
set -euo pipefail

# Oktin one-command installer for Linux (x86_64 / ARM64 SBC) and macOS (Apple Silicon / Intel).
# Works both from a local git checkout (`./install.sh`) and via curl:
#   curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash
#
# Zero sudo, zero Python, zero Docker.

INSTALL_DIR="${OKTIN_INSTALL_DIR:-$HOME/.local/bin}"
BACKEND="${OKTIN_BACKEND:-auto}"
if [[ "${OKTIN_CUDA:-}" == "1" ]]; then
  BACKEND="cuda"
elif [[ "${OKTIN_CUDA:-}" == "0" ]]; then
  BACKEND="cpu"
fi
REPO_URL="${OKTIN_REPO_URL:-https://github.com/oktin-labs/oktin.git}"
REF="${OKTIN_REF:-main}"

for arg in "$@"; do
  case "$arg" in
    --auto)   BACKEND="auto" ;;
    --cuda)   BACKEND="cuda" ;;
    --rocm)   BACKEND="rocm" ;;
    --metal)  BACKEND="metal" ;;
    --vulkan) BACKEND="vulkan" ;;
    --cpu)    BACKEND="cpu" ;;
    --help|-h)
      cat <<'USAGE'
Usage: install.sh [--auto | --cuda | --rocm | --metal | --vulkan | --cpu]

Options:
  --auto     Auto-detect available GPU backends (CUDA, ROCm, Metal, Vulkan) [default]
  --cuda     Build with NVIDIA CUDA support (--features cuda)
  --rocm     Build with AMD ROCm/HIP support (--features rocm)
  --metal    Build with Apple Silicon Metal support (--features metal)
  --vulkan   Build with Vulkan 1.3 compute support (--features vulkan)
  --cpu      Build CPU-only

Environment:
  OKTIN_INSTALL_DIR   Destination directory (default: $HOME/.local/bin)
  OKTIN_BACKEND       auto, cpu, cuda, rocm, metal, vulkan, or comma-separated list (default: auto)
  OKTIN_CUDA          Legacy alias: 1 -> cuda, 0 -> cpu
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

DETECTED=()
OS_NAME="$(uname -s)"
has_nvcc() {
  command -v nvcc >/dev/null 2>&1 || [[ -x /usr/local/cuda/bin/nvcc ]] || compgen -G "/usr/local/cuda-*/bin/nvcc" >/dev/null 2>&1
}
has_hipcc() {
  command -v hipcc >/dev/null 2>&1 || [[ -x /opt/rocm/bin/hipcc ]]
}
has_vulkan() {
  (command -v glslangValidator >/dev/null 2>&1 || command -v glslc >/dev/null 2>&1) && (
    (command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q "libvulkan\.so\.1") ||
    compgen -G "/usr/lib*/libvulkan.so.1" >/dev/null 2>&1 ||
    compgen -G "/usr/lib/*/libvulkan.so.1" >/dev/null 2>&1
  )
}

if [[ "$BACKEND" == "auto" ]]; then
  if [[ "$OS_NAME" == "Darwin" ]]; then
    if command -v clang >/dev/null 2>&1; then
      DETECTED+=(metal)
    fi
  elif [[ "$OS_NAME" == "Linux" ]]; then
    has_nvcc && DETECTED+=(cuda)
    has_hipcc && DETECTED+=(rocm)
    has_vulkan && DETECTED+=(vulkan)
  fi
elif [[ "$BACKEND" != "cpu" ]]; then
  IFS=',' read -ra DETECTED <<< "$BACKEND"
fi

FEATURES=()
if [[ "${#DETECTED[@]}" -gt 0 ]]; then
  FEATURE_STR="$(IFS=','; echo "${DETECTED[*]}")"
  FEATURES=(--features "$FEATURE_STR")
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
