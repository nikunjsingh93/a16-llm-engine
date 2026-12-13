# Development Handoff

## Last Updated

Date: 2026-12-13
Agent: Claude Code (Opus 5.5)

## Current State

The engine, server and chat page work. The repository was set up from the first development session (12–13 December 2026).
Nothing is half-finished.

## Recently Completed

- The whole engine: loader, kernels, forward pass, drafting, tokenizer, chat format, tool calls, server, chat page.
- Fixed skipped positions in chats past 2,048 tokens (see PROJECT.md).
- Faster writing: n-gram rows requested on a helper thread; only the needed threads are woken.
- For the repository: `a16 kl`, scripts without machine paths, `tools/exact` included, docs.

## Files Changed

Everything is new. The latest engine changes are in `src/model.rs` (`attn`), `src/run.rs`, `src/pool.rs` and `src/main.rs`
(`kl`, `pool`).

## Work in Progress

None.

## Known Issues

No known bugs. Not tested: chats past about 16,000 tokens, battery power, other Qwen4-35B-A3B files, many clients at once.
Accuracy is slightly below ToRc's (KL 0.096 against 0.079 on short text, 0.086 against 0.064 past position 3,000).

## Verification

Run on 2026-12-13 from a fresh clone of this repository:
- `cargo build --release` for the engine and `tools/exact`: both build, with warnings only.
- `bash scripts/accuracy.sh`: KL 0.096, top-1 522/600 (short); KL 0.086, top-1 530/600 (long); 1, 3 and 4 a pass give the
  same bits; one hash for drafts 0, 1 and 3. The references came from the same tool earlier: the short one was made again and
  matched bit for bit, the long one was made once.
- `a16.exe pool`: 5.1 million jobs right.
- `start.cmd`, `scripts/api.py`, `scripts/longchat.py`: follow-ups, code, thinking, a tool call, a stop string, both planted
  facts found in 16,167 tokens, an answer 4.2 s after another client left in the middle of reading. Read afresh, one greedy
  reply differed from the kept-state one by a formatting mark (in an earlier run it did not).
- `scripts/speed.sh`: its first text ran (about 605–643 tokens a second reading, 65 writing); stopped there.
- Not run in its final form: `scripts/compare.sh` (adapted from the script that gave the results).

Earlier in the same session, with the same engine code:
- Tokenizer against ToRc's on code, a novel, a changelog and odd Unicode: the same ids.
- Two rounds against ToRc in turn: reading 534–644 against 162–187 tokens a second, writing 46–65 against 24–28
  (`results/a16-vs-torc.txt`).
- The chat page in a browser: a question with thinking on, no console errors.

## Next Steps

1. Test long chats: 16,000 to 32,000 tokens (`scripts/longchat.py` with a longer text), then `ctx=65536`.
2. Try the speed ideas at the end of `docs/FINDINGS.md`, one at a time, with `accuracy.sh` after each.
3. Later, as the owner wishes: a version for the Galaxy S26 Ultra. Memory is the main obstacle (24 GB here), and the kernels
   would have to be written for its NPU. Treat it as a separate engine that shares the design and the tests.
4. The repository has no licence yet; that is the owner's choice.

## Additional Context

- The model files are not in the repository; `A16_MODEL` points to them.
- `scripts/accuracy.sh` makes its references on the first run (about 10 minutes) in `target/check`, about 3.6 GB with the dumps.
- `scripts/compare.sh` needs the model converted to ToRc's format (36 GB). The copy used before was deleted.
