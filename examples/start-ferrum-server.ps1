# Recommended Ferrum server flags for Qwen3 / Qwen3.5 / Qwen4 / Muse Glimmer models (Windows).
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,
    [int]$Port = 8080,
    [int]$Ctx = 65536,
    [int]$Parallel = 2,
    [string]$Backend = "auto"
)

$ferrum = Join-Path $PSScriptRoot "..\bin\ferrum.exe"
if (-not (Test-Path $ferrum)) { $ferrum = "ferrum" }

& $ferrum serve `
    -m $ModelPath `
    --host 127.0.0.1 `
    --port $Port `
    --backend $Backend `
    --hybrid-auto `
    -c $Ctx `
    -np $Parallel `
    -kvu `
    -ctk q8_0 `
    -ctv q8_0 `
    --spec-type draft-mtp `
    --spec-draft-n-max 2
