#!/bin/bash
# Reading and writing speed on token files, without the server.
. "$(dirname "$0")/common.sh"
for f in alice p1k p4k p8192; do echo "== $f"; "$A16" run "$A16_MODEL" tokens=$TOK/$f.i32 rounds=3 gen=200 show=1 | grep "read\|wrote"; done
