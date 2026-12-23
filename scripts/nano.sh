#!/bin/bash
# Mistral 5 Nano on two laptops joined by Thunderbolt. The model's file and its mtp- file must be on both.
#   on the second, first:  nano.sh help <first .gguf> <its address on the link>:<port>   (waits, with little memory, and serves again after each stop)
#   on the first:          nano.sh <first .gguf> <that address>:<port> [port=8190 ctx=16384 pt=threads draft=3]
# Then http://127.0.0.1:<port> on the first: the chat page, and the API under /v1. Ctrl+C ends either.
D=$(cd "$(dirname "$0")/.." && pwd)
A16=${A16:-$D/a16}; [ -x "$A16" ] || A16=$D/target/release/a16
[ -x "$A16" ] || { echo "no a16 at $A16: set A16"; exit 1; }
if [ "$1" = help ]; then
  while :; do "$A16" nano-help "$2" at="$3" "${@:4}"; sleep 1; done
fi
[ -f "$1" ] && [ -n "$2" ] || { sed -n 2,5p "$0"; exit 1; }
exec "$A16" serve "$1" peer="$2" "${@:3}"
