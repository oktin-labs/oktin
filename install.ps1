# Oktin one-command installer for Windows (x86_64 & ARM64).
# Works both from a local checkout (`.\install.ps1`) and via PowerShell:
#   irm https://raw.githubusercontent.com/oktin-labs/oktin/main/install.ps1 | iex
#
# Zero admin rights, zero Python, zero Docker.

$ErrorActionPreference = "Stop"

$InstallDir = if ($env:OKTIN_INSTALL_DIR) { $env:OKTIN_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "oktin\bin" }
$Backend = if ($env:OKTIN_BACKEND) { $env:OKTIN_BACKEND.ToLower() } else { "auto" }
$RepoUrl = if ($env:OKTIN_REPO_URL) { $env:OKTIN_REPO_URL } else { "https://github.com/oktin-labs/oktin.git" }
$Ref = if ($env:OKTIN_REF) { $env:OKTIN_REF } else { "main" }

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Error "cargo not found. Install Rust via https://rustup.rs and re-run."
    exit 1
}

$TmpDir = $null
$WorkDir = (Get-Location).Path

try {
    if (-not ((Test-Path (Join-Path $WorkDir "Cargo.toml")) -and (Test-Path (Join-Path $WorkDir "crates\oktin-daemon")))) {
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            Write-Error "git not found. Install Git for Windows or clone oktin-labs/oktin manually."
            exit 1
        }
        $TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("oktin-install-" + [System.Guid]::NewGuid().ToString("N"))
        Write-Host "==> Cloning oktin ($Ref)..."
        git clone --depth 1 --branch $Ref $RepoUrl $TmpDir | Out-Null
        $WorkDir = $TmpDir
    }

    Push-Location $WorkDir
    try {
        $Detected = @()
        if ($Backend -eq "auto") {
            if (Get-Command nvcc -ErrorAction SilentlyContinue) {
                $Detected += "cuda"
            }
            $HasShaderCompiler = (Get-Command glslangValidator -ErrorAction SilentlyContinue) -or (Get-Command glslc -ErrorAction SilentlyContinue)
            $HasVulkanDll = Test-Path (Join-Path $env:SystemRoot "System32\vulkan-1.dll")
            if ($HasShaderCompiler -and $HasVulkanDll) {
                $Detected += "vulkan"
            }
        } elseif ($Backend -ne "cpu") {
            $Detected = $Backend -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ }
        }

        $DaemonArgs = @("build", "--release", "-p", "oktin-daemon")
        if ($Detected.Count -gt 0) {
            $FeatureStr = ($Detected -join ",")
            $DaemonArgs += @("--features", $FeatureStr)
            Write-Host "==> Building oktin (release, features=$FeatureStr)..."
        } else {
            Write-Host "==> Building oktin (release, CPU)..."
        }
        & cargo @DaemonArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        Write-Host "==> Building oktin-edge (release)..."
        cargo build --release -p oktin-edge
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
        Copy-Item -Force "target\release\oktin.exe" (Join-Path $InstallDir "oktin.exe")
        Copy-Item -Force "target\release\oktin-edge.exe" (Join-Path $InstallDir "oktin-edge.exe")
    } finally {
        Pop-Location
    }

    Write-Host "==> Installed:"
    Write-Host "    $(Join-Path $InstallDir 'oktin.exe')"
    Write-Host "    $(Join-Path $InstallDir 'oktin-edge.exe')"

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $UserPath -or ($UserPath -notlike "*$InstallDir*")) {
        Write-Host ""
        Write-Host "Add Oktin to your user PATH with:"
        Write-Host "  [Environment]::SetEnvironmentVariable('Path', `$env:Path + ';$InstallDir', 'User')"
    }

    Write-Host ""
    Write-Host "Run 'oktin doctor' to verify detected CPU SIMD, RAM, GPU, and IPC health."
} finally {
    if ($TmpDir -and (Test-Path $TmpDir)) {
        Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
    }
}
