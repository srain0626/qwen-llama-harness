# Recommended llama-server flags for Qwen3 / Qwen3.5 / Qwen4 thinking models (Windows).
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,
    [int]$Port = 8080,
    [int]$Ctx = 65536
)

llama-server `
    -m $ModelPath `
    --host 127.0.0.1 `
    --port $Port `
    -ngl 99 `
    -c $Ctx `
    -fa on `
    --cache-type-k q8_0 `
    --cache-type-v q8_0 `
    --jinja `
    --reasoning-format deepseek `
    --temp 0.6 `
    --top-p 0.95 `
    --top-k 20
