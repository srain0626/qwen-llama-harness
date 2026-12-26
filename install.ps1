# Ferrum Unified Backend + Agent Harness Installer (Windows PowerShell 5.1+)
param(
    [switch]$Rebuild,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
$BinExe = Join-Path $RepoRoot "bin\ferrum.exe"
$RelExe = Join-Path $RepoRoot "rust_backend\target\release\ferrum.exe"
$Manifest = Join-Path $RepoRoot "rust_backend\Cargo.toml"
$LockFile = Join-Path $RepoRoot "rust_backend\Cargo.lock"

$Exe = $null
if (-not $Rebuild -and (Test-Path $BinExe)) {
    $Exe = $BinExe
} elseif (-not $Rebuild -and (Test-Path $RelExe)) {
    $Exe = $RelExe
} else {
    Write-Host "[ferrum install] Building pure-Rust ferrum binary (zero external crates)..."
    & cargo build --release --manifest-path $Manifest
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release failed (exit=$LASTEXITCODE)"
    }
    if (Test-Path $LockFile) { Remove-Item -Force $LockFile }
    New-Item -ItemType Directory -Force -Path (Split-Path $BinExe) | Out-Null
    Copy-Item -Force $RelExe $BinExe
    $Exe = $BinExe
}

& $Exe install @ForwardArgs
exit $LASTEXITCODE
