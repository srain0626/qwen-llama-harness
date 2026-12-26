#!/usr/bin/env bash
# Recommended Ferrum server flags for Qwen3 / Qwen3.5 / Qwen4 / Muse Glimmer models.
# Replace MODEL_PATH with the path to your local GGUF file.
set -euo pipefail

MODEL_PATH="${1:?Usage: $0 /path/to/model.gguf}"
PORT="${PORT:-8080}"
CTX="${CTX:-65536}"
PARALLEL="${PARALLEL:-2}"
BACKEND="${BACKEND:-auto}"

exec ferrum serve \
  -m "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --backend "$BACKEND" \
  --hybrid-auto \
  -c "$CTX" \
  -np "$PARALLEL" \
  -kvu \
  -ctk q8_0 \
  -ctv q8_0 \
  --spec-type draft-mtp \
  --spec-draft-n-max 2
