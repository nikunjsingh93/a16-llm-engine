# Findings

Measured on 12 and 13 December 2026 on one Zenbook A16, on AC power, unless it says otherwise.

## The machine

- 18 cores in three clusters of six: 0–5 slower, 6–11 and 12–17 fast. Each cluster has one SME matrix unit (SME1, no SME2,
  64-byte vectors). All cores have i8mm, bf16 and dot product instructions.
- Memory reads at about 163 GB/s with all cores.
- 8-bit matrix products: three threads on the SME units do about 4.3 TMAC/s, fifteen threads of NEON SMMLA also about 4.3,
  and both together about 7.2. Neither alone is enough, so reading uses both on one work queue.
- Sixteen scattered rows of the n-gram table take about 1.5 to 2 ms from the SSD, however they are asked for.

`tools/probe/probe.rs` and `a16 kern` measure these.

## Where the speed comes from

**Reading**
1. Blocks of 2,048 tokens. A layer's tokens are grouped by expert, so an expert is expanded from Q4 to int8 once and used for
   all of its tokens.
2. Weights are stored so that SMOPA (SME) and SDOT/SMMLA (NEON) read the same bytes and get the same integer sums. Which core
   does what does not change the result.
3. Gated DeltaNet, the recurrent three quarters of the layers, goes 16 tokens at a time: the state is read and written once
   a block, with small corrections between the block's tokens, and not three times a token.
4. Attention takes the 8 query heads that share a key/value head together, so each key and value is loaded once.

**Writing**
1. The model has its own draft block (MTP). It guesses up to three tokens, as many as are expected to pay given their
   probabilities and the measured times. One pass checks them. On the ten chat prompts about 60% of guesses were right.
   That takes writing from about 35 to 55 tokens a second.
2. The draft block scores only the first 32,768 token ids and those near ids already seen, not all 248,320.
3. Twelve threads by default, not eighteen.
4. Asking for n-gram rows on a helper thread and waking only the threads a job needs took sampled chat from 46 to 54–55 tokens
   a second, and greedy chat from 33.

**Chats**: the recurrent state can't be rolled back, so copies (about 66 MB each) are kept at the ends of prompts. A follow-up
goes on from the nearest one: 16,338 tokens with 28 new ones took 0.19 s.

## Accuracy

The reference is the same model with the GGUF's weights in f32 and no 8-bit rounding (`tools/exact` with `hp=2`; keys and
values are still kept as f16). ToRc is rounded too, so it can't be the judge.

- This model amplifies noise. A relative error of 1e-5 in the activations already gives KL 0.002, 1e-3 gives 0.050 and 1e-2
  gives 0.078. So differences of 0.01 to 0.02 between engines mean little.
- One 8-bit scale a vector: KL 0.158. One a 256 columns: 0.146. Most of the loss is in a few places, the stream mixers' low
  rank above all ([results/rounding-short.txt](../results/rounding-short.txt): KL when the named parts are exact).
- The cure is a second int8 plane holding what the first one's rounding left, for the mixers' low rank, the recurrent and
  attention outputs and the experts' middle: 0.089. Scales for 512 columns cost nothing more (0.091); 1,024 gives 0.101.
- Memorised text (Alice in Wonderland) hid all of this: there the first version looked fine.

Final: KL 0.096 at the start of a text (ToRc 0.079) and 0.086 past position 3,000 (ToRc 0.064). So this engine is slightly
behind ToRc; the likeliest next token agrees about as often (522 against 537, and 530 against 532, of 600).

A trap we fell into: the switch that turned rounding off in `tools/exact` was renumbered, and a run with the old number quietly
gave an ordinary rounded run as the "exact" reference for long text. The numbers it gave (0.113 and 0.123) were wrong.
Rebuilding the short reference and comparing it bit for bit with the old one showed it.

## The bug in long chats

Past 2,048 tokens each token attends to 512 chosen pools of 4 positions plus the 0 to 3 newest positions. A pass of 2 to 4
tokens split that work by the **last** token's number of positions, but an earlier token can have up to 3 more. Its newest
positions were never scored, and stale numbers stood in for them. Nothing crashed and replies read well. It showed only
in a comparison of logits past position 3,000: KL 0.198 and top-1 483, against 0.086 and 530 after the fix. The fix is to take the largest count in the pass.

Lessons: check accuracy where the algorithm changes (here, past 2,048), and check that the number of tokens a pass takes does not
change a single bit. `scripts/accuracy.sh` does both.

## Things that looked like bugs and weren't

- A test "hung" for over two hours: the laptop had gone into standby. Look at the power log first.
- Two heavy runs at once make timeouts and wrong speeds. Run one at a time.

## Background: the phone engine and the paper

This project was prompted by two things.

- [A post by Paolo Rosson](https://x.com/redp314/status/2130027338125721705) (7 December 2026) about Qwen4-35B-A3B on a Galaxy
  Z Fold 8, in C written from scratch that runs directly on the phone's NPU, without llama.cpp or Qualcomm's AI libraries. The
  claims: about 520 tokens a second reading and 22 writing, in 6 GB of memory, with a whole expert layer inside the chip's
  8 MB of fast memory and an 11.5 GB table streamed from storage. We found no code, quantization details, accuracy numbers or
  independent reproduction. 6 GB for 35B weights is about 1.4 bits each, so either the weights are far smaller than Q4 or parts
  of them are streamed. Which one is not known, so it can't be compared with this engine.
- [arXiv 2612.03253](https://arxiv.org/html/2612.03253v1), WeaveLayer, is about serving on data-centre GPUs. What carries over
  is the method: code written by AI agents, checked at every step against a trusted reference.

## Ideas not tried

- Helper threads that expand experts for the SME threads while reading.
- bf16 keys and values (BFMMLA) for attention.
- A cheaper first pass over the output layer when writing.
- The laptop's NPU or GPU. This engine uses neither.
