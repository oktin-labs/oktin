#!/usr/bin/env bash
set -euo pipefail

# Oktin one-command installer for Linux (x86_64 / ARM64 SBC) and macOS (Apple Silicon / Intel).
# Works both via curl (downloads pre-built release binaries with source-build fallback)
# and from a local git checkout (`./install.sh`):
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
REPO="${OKTIN_REPO:-oktin-labs/oktin}"
REPO_URL="${OKTIN_REPO_URL:-https://github.com/${REPO}.git}"
REF="${OKTIN_REF:-main}"
VERSION="${OKTIN_VERSION:-latest}"
FROM_SOURCE="${OKTIN_FROM_SOURCE:-0}"
ALLOW_UNVERIFIED="${OKTIN_ALLOW_UNVERIFIED:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --auto)        BACKEND="auto"; shift ;;
    --cuda)        BACKEND="cuda"; shift ;;
    --rocm)        BACKEND="rocm"; shift ;;
    --metal)       BACKEND="metal"; shift ;;
    --vulkan)      BACKEND="vulkan"; shift ;;
    --cpu)         BACKEND="cpu"; shift ;;
    --from-source) FROM_SOURCE="1"; shift ;;
    --allow-unverified) ALLOW_UNVERIFIED="1"; shift ;;
    --version)
      if [[ $# -lt 2 ]]; then
        echo "Error: --version requires a tag (e.g. v0.1.3 or latest)." >&2
        exit 1
      fi
      VERSION="$2"
      shift 2
      ;;
    --version=*)   VERSION="${1#*=}"; shift ;;
    --help|-h)
      cat <<'USAGE'
Usage: install.sh [--auto | --cuda | --rocm | --metal | --vulkan | --cpu] [--from-source] [--allow-unverified] [--version <tag>]

Options:
  --auto              Auto-detect available GPU backends (CUDA, ROCm, Metal, Vulkan) [default]
  --cuda              Build with NVIDIA CUDA support (--features cuda)
  --rocm              Build with AMD ROCm/HIP support (--features rocm)
  --metal             Build with Apple Silicon Metal support (--features metal)
  --vulkan            Build with Vulkan 1.3 compute support (--features vulkan)
  --cpu               Install CPU-only build
  --from-source       Force building from source instead of downloading a pre-built release binary
  --allow-unverified  Allow pre-built binary install without SHA256SUMS.txt verification (insecure)
  --version TAG       Install a specific release tag (e.g. v0.1.3) or 'latest' [default: latest]

Environment:
  OKTIN_INSTALL_DIR        Destination directory (default: $HOME/.local/bin)
  OKTIN_BACKEND            auto, cpu, cuda, rocm, metal, vulkan, or comma-separated list (default: auto)
  OKTIN_CUDA               Legacy alias: 1 -> cuda, 0 -> cpu
  OKTIN_FROM_SOURCE        Set to 1 to force building from source (default: 0)
  OKTIN_ALLOW_UNVERIFIED   Set to 1 to allow unverified pre-built downloads (default: 0)
  OKTIN_VERSION            Release tag to download or 'latest' (default: latest)
  OKTIN_REPO               GitHub repository slug (default: oktin-labs/oktin)
  OKTIN_REF                Git branch or tag to clone when building from source (default: main)
USAGE
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (try --help)" >&2
      exit 1
      ;;
  esac
done

TMP_DIR=""
cleanup() {
  if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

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

print_post_install() {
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
}

select_prebuilt_asset() {
  case "${OS_NAME}:${ARCH_NAME}" in
    Linux:x86_64|Linux:amd64)   echo "oktin-linux-x86_64.tar.gz" ;;
    Linux:aarch64|Linux:arm64)  echo "oktin-linux-aarch64.tar.gz" ;;
    Darwin:arm64|Darwin:aarch64) echo "oktin-macos-aarch64.tar.gz" ;;
    *)                          echo "" ;;
  esac
}

verify_sha256() {
  local file_path="$1"
  local sums_path="$2"
  local asset_name="$3"
  local expected=""
  local actual=""

  expected="$(awk -v name="$asset_name" '$2 == name || $2 == ("*" name) { print $1; exit }' "$sums_path")"
  if [[ -z "$expected" ]]; then
    if [[ "$ALLOW_UNVERIFIED" == "1" ]]; then
      echo "Warning: checksum entry for $asset_name not found in SHA256SUMS.txt; continuing due to --allow-unverified." >&2
      return 0
    fi
    echo "Error: checksum entry for $asset_name not found in SHA256SUMS.txt (pass --allow-unverified to bypass)." >&2
    return 1
  fi

  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file_path" | awk '{ print $1 }')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file_path" | awk '{ print $1 }')"
  else
    if [[ "$ALLOW_UNVERIFIED" == "1" ]]; then
      echo "Warning: neither sha256sum nor shasum found; continuing due to --allow-unverified." >&2
      return 0
    fi
    echo "Error: neither sha256sum nor shasum found for SHA-256 verification (pass --allow-unverified to bypass)." >&2
    return 1
  fi

  if [[ "$actual" != "$expected" ]]; then
    echo "Error: SHA256 mismatch for $asset_name (expected $expected, got $actual)." >&2
    return 1
  fi
  echo "==> Verified SHA256 checksum."
}

try_install_prebuilt() {
  local asset=""
  asset="$(select_prebuilt_asset)"
  if [[ -z "$asset" ]]; then
    return 1
  fi

  local base_url=""
  if [[ "$VERSION" == "latest" ]]; then
    base_url="https://github.com/${REPO}/releases/latest/download"
  else
    base_url="https://github.com/${REPO}/releases/download/${VERSION}"
  fi

  local dl_dir=""
  dl_dir="$(mktemp -d)"
  TMP_DIR="$dl_dir"

  echo "==> Downloading pre-built binary ($asset, version=$VERSION)..."
  if ! curl -fsSL "${base_url}/${asset}" -o "${dl_dir}/${asset}"; then
    echo "Warning: pre-built binary unavailable at ${base_url}/${asset}; falling back to source build." >&2
    return 1
  fi

  if curl -fsSL "${base_url}/SHA256SUMS.txt" -o "${dl_dir}/SHA256SUMS.txt"; then
    if ! verify_sha256 "${dl_dir}/${asset}" "${dl_dir}/SHA256SUMS.txt" "$asset"; then
      return 1
    fi
  elif [[ "$ALLOW_UNVERIFIED" == "1" ]]; then
    echo "Warning: SHA256SUMS.txt unavailable; continuing due to --allow-unverified." >&2
  else
    echo "Error: failed to download SHA256SUMS.txt from ${base_url}/SHA256SUMS.txt; refusing unverified binary (pass --allow-unverified or --from-source)." >&2
    return 1
  fi

  mkdir -p "${dl_dir}/extract"
  tar -xzf "${dl_dir}/${asset}" -C "${dl_dir}/extract"
  if [[ ! -f "${dl_dir}/extract/oktin" || ! -f "${dl_dir}/extract/oktin-edge" ]]; then
    echo "Warning: archive missing expected binaries; falling back to source build." >&2
    return 1
  fi

  mkdir -p "$INSTALL_DIR"
  install -m 755 "${dl_dir}/extract/oktin" "$INSTALL_DIR/oktin"
  install -m 755 "${dl_dir}/extract/oktin-edge" "$INSTALL_DIR/oktin-edge"
  return 0
}

IN_LOCAL_CHECKOUT=0
if [[ -f "Cargo.toml" && -d "crates/oktin-daemon" ]]; then
  IN_LOCAL_CHECKOUT=1
fi

SHOULD_USE_PREBUILT=0
if [[ "$IN_LOCAL_CHECKOUT" == "0" && "$FROM_SOURCE" != "1" ]]; then
  case "$BACKEND" in
    cuda|rocm|vulkan)
      SHOULD_USE_PREBUILT=0
      ;;
    auto)
      if [[ "$OS_NAME" == "Linux" ]] && (has_nvcc || has_hipcc); then
        SHOULD_USE_PREBUILT=0
      else
        SHOULD_USE_PREBUILT=1
      fi
      ;;
    *)
      SHOULD_USE_PREBUILT=1
      ;;
  esac
fi

if [[ "$SHOULD_USE_PREBUILT" == "1" ]] && command -v curl >/dev/null 2>&1 && command -v tar >/dev/null 2>&1; then
  if try_install_prebuilt; then
    print_post_install
    exit 0
  fi
fi

# Source build fallback (also used inside local checkouts or for CUDA/ROCm/Vulkan builds).
if ! command -v cargo >/dev/null 2>&1; then
  echo "Error: cargo not found. Install Rust first: https://rustup.rs" >&2
  exit 1
fi

if [[ "$IN_LOCAL_CHECKOUT" == "1" ]]; then
  WORK_DIR="$(pwd)"
else
  if ! command -v git >/dev/null 2>&1; then
    echo "Error: git not found. Install git or clone ${REPO} manually." >&2
    exit 1
  fi
  if [[ -z "$TMP_DIR" ]]; then
    TMP_DIR="$(mktemp -d)"
  fi
  echo "==> Cloning oktin ($REF)..."
  git clone --depth 1 --branch "$REF" "$REPO_URL" "$TMP_DIR/oktin" >/dev/null
  WORK_DIR="$TMP_DIR/oktin"
fi

DETECTED=()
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
  echo "==> Building oktin ($OS_NAME/$ARCH_NAME, ${FEATURES[*]:-CPU})..."
  cargo build --release --locked -p oktin-daemon "${FEATURES[@]}"
  echo "==> Building oktin-edge..."
  cargo build --release --locked -p oktin-edge

  mkdir -p "$INSTALL_DIR"
  install -m 755 target/release/oktin "$INSTALL_DIR/oktin"
  install -m 755 target/release/oktin-edge "$INSTALL_DIR/oktin-edge"
)

print_post_install
