#!/bin/bash
# Accuracy against exact arithmetic, on 600 tokens from the start of a text and 600 past position 3,000 (where sparse
# attention is at work); that 1, 3 and 4 tokens a pass give the same bits; and that drafts don't change a greedy reply.
# The first run makes the references with tools/exact (several minutes; build it first).
# tools/exact runs on ARM only: elsewhere, copy short.f32 and long.f32 from the Zenbook's target/check first.
. "$(dirname "$0")/common.sh"
unset GOLD # (it would limit the exact arithmetic to some parts)
[ -f "$WORK/short.f32" ] || "$EXACT" run "$A16_MODEL" tokens=$TOK/p600.i32 step=4 hp=2 dt=18 dump="$WORK/short.f32" >/dev/null
[ -f "$WORK/long.f32" ] || "$EXACT" run "$A16_MODEL" tokens=$TOK/p4k.i32 n=3600 from=3000 step=4 block=4 hp=2 dt=18 dump="$WORK/long.f32" >/dev/null
"$A16" run "$A16_MODEL" tokens=$TOK/p600.i32 step=4 dump="$WORK/x.f32" >/dev/null
echo "short text: $("$A16" kl $TOK/p600.i32 "$WORK/short.f32" "$WORK/x.f32")"
for s in 1 3 4; do
  "$A16" run "$A16_MODEL" tokens=$TOK/p4k.i32 n=3600 from=3000 step=$s dump="$WORK/x$s.f32" >/dev/null
  echo "long text, $s a pass: $("$A16" kl $TOK/p4k_tail.i32 "$WORK/long.f32" "$WORK/x$s.f32")"
done
# The dumps of this run are 600 MB each: they are kept only if the passes differ, to be looked at.
cmp "$WORK/x1.f32" "$WORK/x3.f32" && cmp "$WORK/x1.f32" "$WORK/x4.f32" && echo "1, 3 and 4 a pass: the same bits" &&
  rm -f "$WORK/x.f32" "$WORK/x1.f32" "$WORK/x3.f32" "$WORK/x4.f32"
for d in 0 1 3; do
  echo "drafts $d: $("$A16" run "$A16_MODEL" tokens=$TOK/p4k.i32 rounds=1 gen=320 drafts=$d show=1 | grep "first 300\|wrote" | tr '\n' ' ')"
done
