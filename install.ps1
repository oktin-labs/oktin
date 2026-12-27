# Oktin one-command installer for Windows (x86_64 & ARM64).
# Works both via PowerShell (downloads pre-built release binaries with source-build fallback)
# and from a local checkout (`.\install.ps1`):
#   irm https://raw.githubusercontent.com/oktin-labs/oktin/main/install.ps1 | iex
#
# Zero admin rights, zero Python, zero Docker.

param(
    [switch]$AllowUnverified
)

$ErrorActionPreference = "Stop"

$InstallDir = if ($env:OKTIN_INSTALL_DIR) { $env:OKTIN_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "oktin\bin" }
$Backend = if ($env:OKTIN_BACKEND) { $env:OKTIN_BACKEND.ToLower() } else { "auto" }
$Repo = if ($env:OKTIN_REPO) { $env:OKTIN_REPO } else { "oktin-labs/oktin" }
$RepoUrl = if ($env:OKTIN_REPO_URL) { $env:OKTIN_REPO_URL } else { "https://github.com/$Repo.git" }
$Ref = if ($env:OKTIN_REF) { $env:OKTIN_REF } else { "main" }
$Version = if ($env:OKTIN_VERSION) { $env:OKTIN_VERSION } else { "latest" }
$FromSource = ($env:OKTIN_FROM_SOURCE -eq "1")
$AllowUnverified = $AllowUnverified.IsPresent -or ($env:OKTIN_ALLOW_UNVERIFIED -eq "1")

$TmpDir = $null
$WorkDir = (Get-Location).Path
$InLocalCheckout = (Test-Path (Join-Path $WorkDir "Cargo.toml")) -and (Test-Path (Join-Path $WorkDir "crates\oktin-daemon"))

function Write-PostInstall {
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
}

function Initialize-MsvcEnvironment {
    # nvcc invokes cl.exe for host code on Windows; VS BuildTools does not add it to PATH by default.
    if (Get-Command cl.exe -ErrorAction SilentlyContinue) { return $true }

    $VsWhere = Join-Path "${env:ProgramFiles(x86)}" "Microsoft Visual Studio\Installer\vswhere.exe"
    $VsPath = $null
    if (Test-Path $VsWhere) {
        try {
            $VsPath = & $VsWhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null | Select-Object -First 1
        } catch {
            $VsPath = $null
        }
    }
    if (-not $VsPath) { return $false }

    $DevShellDll = Join-Path $VsPath "Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    if (-not (Test-Path $DevShellDll)) { return $false }

    try {
        Import-Module $DevShellDll -ErrorAction Stop
        Enter-VsDevShell -VsInstallPath $VsPath -DevCmdArguments "-arch=x64 -host_arch=x64" -ErrorAction Stop | Out-Null
    } catch {
        return $false
    }

    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { return $false }
    Write-Host "==> Loaded MSVC x64 build environment from $VsPath"
    return $true
}

function Get-PrebuiltAssetName {
    $Arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToLower()
    switch ($Arch) {
        "x64"   { return "oktin-windows-x86_64.zip" }
        "arm64" { return "oktin-windows-aarch64.zip" }
        default { return "" }
    }
}

function Try-InstallPrebuilt {
    $Asset = Get-PrebuiltAssetName
    if (-not $Asset) { return $false }

    $BaseUrl = if ($Version -eq "latest") {
        "https://github.com/$Repo/releases/latest/download"
    } else {
        "https://github.com/$Repo/releases/download/$Version"
    }

    $DlDir = Join-Path ([System.IO.Path]::GetTempPath()) ("oktin-dl-" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $DlDir | Out-Null
    $script:TmpDir = $DlDir

    $ArchivePath = Join-Path $DlDir $Asset
    $SumsPath = Join-Path $DlDir "SHA256SUMS.txt"
    $ExtractDir = Join-Path $DlDir "extract"

    Write-Host "==> Downloading pre-built binary ($Asset, version=$Version)..."
    try {
        Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $ArchivePath -UseBasicParsing
    } catch {
        Write-Warning "Pre-built binary unavailable at $BaseUrl/$Asset; falling back to source build."
        return $false
    }

    $ChecksumOk = $false
    try {
        Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -UseBasicParsing
        $ExpectedLine = Get-Content $SumsPath | Where-Object { $_ -match ("\s\*?" + [regex]::Escape($Asset) + "$") } | Select-Object -First 1
        if ($ExpectedLine) {
            $Expected = ($ExpectedLine -split "\s+")[0].ToLower()
            $Actual = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLower()
            if ($Actual -ne $Expected) {
                Write-Warning "SHA256 mismatch for $Asset (expected $Expected, got $Actual)."
                return $false
            }
            Write-Host "==> Verified SHA256 checksum."
            $ChecksumOk = $true
        } else {
            Write-Warning "Checksum entry for $Asset not found in SHA256SUMS.txt."
        }
    } catch {
        Write-Warning "SHA256SUMS.txt could not be downloaded from $BaseUrl/SHA256SUMS.txt."
    }
    if (-not $ChecksumOk) {
        if ($AllowUnverified) {
            Write-Warning "Continuing without SHA256 verification due to -AllowUnverified."
        } else {
            Write-Warning "Refusing unverified binary (pass -AllowUnverified or set OKTIN_FROM_SOURCE=1)."
            return $false
        }
    }

    Expand-Archive -Path $ArchivePath -DestinationPath $ExtractDir -Force
    $OktinExe = Join-Path $ExtractDir "oktin.exe"
    $EdgeExe = Join-Path $ExtractDir "oktin-edge.exe"
    if (-not ((Test-Path $OktinExe) -and (Test-Path $EdgeExe))) {
        Write-Warning "Archive missing expected binaries; falling back to source build."
        return $false
    }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Copy-Item -Force $OktinExe (Join-Path $InstallDir "oktin.exe")
    Copy-Item -Force $EdgeExe (Join-Path $InstallDir "oktin-edge.exe")
    return $true
}

try {
    $HasNvcc = [bool](Get-Command nvcc -ErrorAction SilentlyContinue)
    $BackendList = $Backend -split "," | ForEach-Object { $_.Trim() }
    $NeedsCuda = ($BackendList -contains "cuda") -or (($Backend -eq "auto") -and $HasNvcc)
    if ($NeedsCuda -and -not (Initialize-MsvcEnvironment)) {
        Write-Error "CUDA source build requires MSVC's cl.exe in PATH, but no Visual Studio C++ toolchain could be loaded. Install the 'Desktop development with C++' workload via Visual Studio Build Tools (https://visualstudio.microsoft.com/visual-cpp-build-tools/), or run this installer from a 'Developer Command Prompt for VS'."
        exit 1
    }

    $ShouldUsePrebuilt = (-not $InLocalCheckout) -and (-not $FromSource) -and (
        ($Backend -eq "cpu") -or (($Backend -eq "auto") -and (-not $HasNvcc))
    )

    if ($ShouldUsePrebuilt) {
        if (Try-InstallPrebuilt) {
            Write-PostInstall
            exit 0
        }
    }

    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Write-Error "cargo not found. Install Rust via https://rustup.rs and re-run."
        exit 1
    }

    if (-not $InLocalCheckout) {
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            Write-Error "git not found. Install Git for Windows or clone $Repo manually."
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
            if ($HasNvcc) {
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

        $DaemonArgs = @("build", "--release", "--locked", "-p", "oktin-daemon")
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
        cargo build --release --locked -p oktin-edge
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
        Copy-Item -Force "target\release\oktin.exe" (Join-Path $InstallDir "oktin.exe")
        Copy-Item -Force "target\release\oktin-edge.exe" (Join-Path $InstallDir "oktin-edge.exe")
    } finally {
        Pop-Location
    }

    Write-PostInstall
} finally {
    if ($TmpDir -and (Test-Path $TmpDir)) {
        Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
    }
}
