#!/usr/bin/env bash
# Recommended llama-server flags for Qwen3 / Qwen3.5 / Qwen4 thinking models.
# Replace MODEL_PATH with the path to your local GGUF file.
set -euo pipefail

MODEL_PATH="${1:?Usage: $0 /path/to/Qwen-model.gguf}"
PORT="${PORT:-8080}"
CTX="${CTX:-65536}"

exec llama-server \
  -m "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  -ngl 99 \
  -c "$CTX" \
  -fa on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --jinja \
  --reasoning-format deepseek \
  --temp 0.6 \
  --top-p 0.95 \
  --top-k 20
