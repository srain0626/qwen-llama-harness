#!/usr/bin/env sh
# Ferrum Unified Backend + Agent Harness Installer (Linux / macOS)
set -eu

REPO_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
BIN_EXE="$REPO_ROOT/bin/ferrum"
REL_EXE="$REPO_ROOT/rust_backend/target/release/ferrum"
MANIFEST="$REPO_ROOT/rust_backend/Cargo.toml"
LOCK_FILE="$REPO_ROOT/rust_backend/Cargo.lock"

REBUILD=0
if [ "${1:-}" = "--rebuild" ]; then
    REBUILD=1
    shift
fi

if [ "$REBUILD" -eq 0 ] && [ -x "$BIN_EXE" ]; then
    EXE="$BIN_EXE"
elif [ "$REBUILD" -eq 0 ] && [ -x "$REL_EXE" ]; then
    EXE="$REL_EXE"
else
    echo "[ferrum install] Building pure-Rust ferrum binary (zero external crates)..."
    cargo build --release --manifest-path "$MANIFEST"
    rm -f "$LOCK_FILE"
    mkdir -p "$REPO_ROOT/bin"
    cp "$REL_EXE" "$BIN_EXE"
    chmod +x "$BIN_EXE"
    EXE="$BIN_EXE"
fi

exec "$EXE" install "$@"
