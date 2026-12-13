#!/bin/bash
# This engine, ToRc and llama.cpp in turn, one loaded at a time, all asked over HTTP by the same clients: ToRc's benchmark
# texts, ten chat prompts, and the pictures of pictures.py. An engine whose paths are not set is left out.
#   TORC, TORC_MODEL   a built ToRc checkout, and the same weights converted to .torc (it also has the benchmark client)
#   LLAMA              the folder with llama-server.exe; LLAMA_ARGS its settings (the default is what was fastest here)
#   MMPROJ             the vision file; ROUNDS, SIZES
#   ORDER              the engines in order, as "llama torc a16"
#   QUICK=1            about a quarter of an hour: one round, two prompt sizes run once, five chat prompts, four pictures
. "$(dirname "$0")/common.sh"
: "${TORC:?set TORC to a ToRc checkout: its benchmark client is used for all}"
MMPROJ=${MMPROJ:-$(ls "$(dirname "$A16_MODEL")"/mmproj* | head -1)}
RUNS=2; [ -n "$QUICK" ] && { export QUICK; RUNS=1; ROUNDS=${ROUNDS:-1}; SIZES=${SIZES:-1k,4k}; }
SIZES=${SIZES:-alice,1k,4k,8k,16k}
one() { # name port command...
  n=$1; port=$2; shift 2
  "$@" > "$WORK/$n.log" 2>&1 & p=$!
  until curl -s -m 2 http://127.0.0.1:$port/v1/models | grep -q '"id"'; do kill -0 $p 2>/dev/null || { echo "$n did not start"; return; }; sleep 1; done
  sleep 25; echo "== $n $(date +%T)"
  node "$TORC/tools/bench/torc-bench.js" $port --sizes $SIZES --runs $RUNS --hwscan none --out "$WORK/ab.csv" 2>&1 | grep read
  [ -z "$QUICK" ] && PORT=$port python "$ROOT/scripts/writing.py" new
  PORT=$port python "$ROOT/scripts/writing.py" ${QUICK:+quick}
  PORT=$port python "$ROOT/scripts/pictures.py" | cut -c1-110
  kill $p; wait $p 2>/dev/null; sleep 20
}
a16() { one a16 8190 "$A16" serve "$A16_MODEL" port=8190 mmproj="$MMPROJ"; }
torc() {
  [ -n "$TORC_MODEL" ] && TORC_NPU=1 TORC_GPU_ATTN=1 TORC_DECODE_THREADS=12 TORC_WARM=wait TORC_MMPROJ="$MMPROJ" \
    one torc 8187 "$TORC/target/release/torc-server.exe" "$TORC_MODEL" 8187 auto 20000 ref
}
llama() {
  [ -n "$LLAMA" ] && one llama.cpp 8188 "$LLAMA/llama-server.exe" -m "$A16_MODEL" --mmproj "$MMPROJ" --image-max-tokens 1024 \
    --port 8188 -c 20000 -np 1 ${LLAMA_ARGS:--t 12 -tb 18 -ub 2048 -b 2048 --spec-type draft-mtp}
}
for r in $(seq ${ROUNDS:-2}); do for e in ${ORDER:-a16 torc llama}; do $e; done; done
