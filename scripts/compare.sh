#!/bin/bash
# This engine and ToRc in turn, one loaded at a time, with ToRc's benchmark client and ten chat prompts.
# Needs: TORC (a ToRc checkout, built) and TORC_MODEL (the same weights converted to .torc).
. "$(dirname "$0")/common.sh"
: "${TORC:?set TORC to a built ToRc checkout}" "${TORC_MODEL:?set TORC_MODEL to the .torc file}"
one() { # name port command...
  n=$1; port=$2; shift 2
  "$@" > "$WORK/$n.log" 2>&1 & p=$!
  until curl -s -m 2 http://127.0.0.1:$port/v1/models >/dev/null; do sleep 1; done
  sleep 25; echo "== $n $(date +%T)"
  node "$TORC/tools/bench/torc-bench.js" $port --sizes alice,1k,4k,8k,16k --runs 2 --hwscan none --out "$WORK/ab.csv" 2>&1 | grep read
  PORT=$port python "$ROOT/scripts/writing.py" new; PORT=$port python "$ROOT/scripts/writing.py"
  kill $p; wait $p 2>/dev/null; sleep 20
}
export TORC_NPU=1 TORC_GPU_ATTN=1 TORC_DECODE_THREADS=12 TORC_WARM=wait
for r in 1 2; do
  one a16 8190 "$A16" serve "$A16_MODEL" port=8190
  one torc 8187 "$TORC/target/release/torc-server.exe" "$TORC_MODEL" 8187 auto 20000 ref
done
