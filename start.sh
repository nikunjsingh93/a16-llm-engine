#!/bin/bash
# Starts the launcher on Linux (x86-64 with AVX2); then open http://127.0.0.1:8190 in a browser on that machine. Ctrl+C stops it.
# The model is loaded when the first request comes, and leaves memory after some minutes without one.
# Settings: settings-linux.txt, or the file A16_SETTINGS names; what is written after start.sh wins, as in ./start.sh port=8200
# The model: A16_MODEL if it is set, else the .gguf files in this folder, else those in ~/Models/Qwen4-35B-Atomic.
. "$(dirname "$0")/scripts/common.sh"
[ -x "$A16" ] || { echo "Build it first: cargo build --release"; exit 1; }
exec "$A16" gate "$A16_MODEL" "$@" "settings=${A16_SETTINGS:-$ROOT/settings-linux.txt}"
