# How to Verify Your Download Is Genuine (Reproducibility)

When you download software from the internet, you should not have to blindly trust it. Every Oktin release comes with:
1. a **digital fingerprint** (`SHA256SUMS.txt`) so you can prove the file was not tampered with,
2. an **ingredient list** (`oktin-v0.1.4-sbom.cdx.json`) listing every library inside, and
3. a **GitHub proof certificate** showing the file was built directly from Oktin's public source code.

## Quick Verification Commands

```bash
# 1. Verify the file fingerprint matches
sha256sum -c SHA256SUMS.txt

# 2. Verify GitHub built it from the official repo
gh attestation verify oktin-linux-x86_64.tar.gz --repo oktin-labs/oktin
gh attestation verify oktin-v0.1.4-sbom.cdx.json --repo oktin-labs/oktin
gh attestation verify SHA256SUMS.txt --repo oktin-labs/oktin
```

## Exact Release Build Settings (For Auditors)

| Setting | Value | Source |
| :--- | :--- | :--- |
| Rust toolchain | `1.101` | `Cargo.toml`, `.github/workflows/release-assets.yml` |
| Rust edition | `2024` | `Cargo.toml` |
| Lockfile enforcement | `--locked` | All CI, matrix, and release build/check/clippy/test commands |
| Release profile | `opt-level = "z"` default (`opt-level = 3` on `oktin-core`, `oktin-quant`, `oktin-backend`, `oktin-cuda`), `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = true` | `[profile.release]` in `Cargo.toml` |
| Deterministic timestamp | `SOURCE_DATE_EPOCH=1700000000` | `.github/workflows/ci.yml`, `.github/workflows/release-assets.yml` |
| Source path remapping | `RUSTFLAGS="--remap-path-prefix=<workspace>=/oktin"` | `.github/workflows/ci.yml`, `.github/workflows/release-assets.yml` (POSIX) |

### Rebuild It Yourself

```bash
export SOURCE_DATE_EPOCH=1700000000
export RUSTFLAGS="--remap-path-prefix=$(pwd)=/oktin"
cargo build --release --locked -p oktin-daemon
cargo build --release --locked -p oktin-edge
```

For macOS Apple Silicon releases, pass `--features metal` to `oktin-daemon`.

### Dual-Target Determinism Test

CI builds `oktin-daemon` twice into two clean folders (`target-repro-a` and `target-repro-b`) and checks that both binaries have the exact same SHA-256 hash:

```bash
export SOURCE_DATE_EPOCH=1700000000
export RUSTFLAGS="--remap-path-prefix=$(pwd)=/oktin"
CARGO_TARGET_DIR=target-repro-a cargo build --release --locked -p oktin-daemon
CARGO_TARGET_DIR=target-repro-b cargo build --release --locked -p oktin-daemon
sha256sum target-repro-a/release/oktin target-repro-b/release/oktin
rm -rf target-repro-a target-repro-b
```

### Generate the Ingredient List (SBOM)

```bash
python3 scripts/generate_sbom.py --version v0.1.4 > oktin-v0.1.4-sbom.cdx.json
```

`scripts/generate_sbom.py` uses Python's standard library only, reads `cargo metadata --locked --format-version 1`, and outputs a deterministic CycloneDX 1.5 JSON file (`uuid.uuid5`).

## Honest Notes on Cross-Machine Differences

Building twice on the **same machine** produces identical bytes. Across **different machines or operating systems**, bytes can still differ slightly because of:
- Different system linkers (`ld`, `lld`, `link.exe`), SDKs, or C libraries (`glibc`, `MSVC`).
- Windows builds not yet enabling `--remap-path-prefix` due to drive-letter/backslash formatting differences.
- OS-specific binary signing headers or platform linker timestamps.
