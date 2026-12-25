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

## Long context

Measured with ToRc's 8k text, warm, and with a long text holding four notes to find.

| context | prompt | reading | writing |
|---|---|---|---|
| 32,768 | 8,147 | 465–560 | 40–43 |
| 131,072 | 8,147 | 581–618 | 54–55 |
| 131,072 | 125,001 | 470 | 41.5 |

The context's size costs memory, not speed (the first row ran first, with other work going on). The full one took 266 s to read. The first
three notes were right; the part of the reply that was kept ends before the fourth;
a follow-up reused 125,237 of 125,259 tokens and began after 0.2 s. Memory: 24 GB at 32k, 30 GB with the 128k context full.

## Choosing pools in long chats

Each token of an attention layer scores every pool of 4 positions before it (25,000 at 100k tokens) and takes the best 512. One
thread went over all their keys for one token: 12.8 MB a layer at 100k. It was the only step whose time grew much with the chat.
Now tokens go over the keys together (8 at a time when reading; when writing, threads share the pools), first with 8-bit keys
(SMMLA, 1.3 ns a pool against 12 in f32). `pick` passes over the pools that are surely too low, by a margin of over 6 standard
deviations of the rounding error, and scores the others exactly. Attention also asks for the scattered keys and values ahead.

100,000 tokens of code, 400 written; the new build, the old, the new again:

| | old | new |
|---|---|---|
| reading, tokens a second | 484 | 534, 511 |
| writing | 45.7 | 52.7, 55.0 |
| choosing pools, reading, us a token | 240 | 82, 85 |
| choosing pools, writing, us a pass | 5,846 | 2,010, 2,038 |
| attention itself, writing, us a pass | 3,607 | 2,208, 2,119 |

At 8,000 tokens reading is the same. The last logits and the 400 ids written are the same as the old build's. Sharing the keys without
the 8-bit look gave only 197 us for reading: by then it was the arithmetic, not the memory.

Contexts of 192k and 256k: set through `settings.txt`, ordinary chats (10,000 tokens with five notes, follow-ups, a picture, a tool
call) were right, with 10.5 to 11.3 GB of 48 free at the least. Neither was filled, at the owner's wish. By the buffers' sizes
(about 30 KB a token) a full one takes about 2 GB (192k) or 4 GB (256k) more than a full 128k.

## Pictures

- The tower is 1.9 T products for a 1024 x 768 picture. In f32 the three SME units and NEON together did about 1.4 T a second. The
  widening f16 FMOPA does 2.3 T on the SME units alone and the weights are f16 anyway, so all products use it: 2.7 s became 1.3 s.
- Against a numpy version in f32: cosine 0.9996 to 0.99998 on average, relative error 0.7 to 3.4%. The f32 version of this tower was
  0.003 to 0.007% off, so the rest is f16 rounding. ToRc's 8-bit tower is 17 to 19% off. The tower amplifies small differences: two
  JPEG decoders differing by a third of a level give 18%.
- The numpy version earned its keep at once: the first tower had heads of 64 channels where the model has 72.
- The JPEG decoder taken from ToRc garbled progressive files with reduced colour (27 levels off on average), a common kind on
  the web: a scan of one component was walked in interleaved order. Fixed here, along with transparency in PNGs, which was dropped.
  Every kind tested is now within 0.4 levels of Pillow on average.

## llama.cpp

Release b13171 runs the model (an older copy did not know its tokenizer). `llama-bench`, 1,024 tokens read and 48 written,
one run each:

| threads | reading, ubatch 512 / 2048 | writing |
|---|---|---|
| 6 | 87 / 87 | 19–21 |
| 12 | 111 / 119 | 24–25 |
| 18 | 131 / 133 | 23–24 |
| GPU, OpenCL | 336 (512) | 4.4 |

Its server on the ten-reply writing test: 18.8 and 24.9 without drafts (greedy, sampled), 20.5 and 25.7 with `draft-mtp`.
The greedy runs came first after each start, so they include a cold start. The GPU run printed "Internal assertion error" while
building its programs; its replies were not checked.

**Against this engine and ToRc** (two short rounds, [results/three-engines.txt](../results/three-engines.txt)): llama.cpp reads at
127–134 and writes at 25–26, ToRc 106–170 and 25–27, this engine 336–597 and 29–48. All three answered the picture questions rightly.
llama.cpp's numbers hardly moved between the rounds; the other two's did. What was checked about that:
- Not the code: the same build alone a few minutes later read 605–639 and wrote 53.
- Its first read after a start was 328, the next 605. Another engine's 36 GB push the n-gram table out of the system's file
  cache, and rows then come from the SSD while a thread also reads the table back in. That fits the slow 4k reads.
- Round 1's slow writing (29; passes went from 37 to 78 ms during the run) is not explained. Heat or the laptop's other use are guesses.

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

## The NPU as a helper for reading (a trial, branch `npu`)

`npu=1 pt=17` lets the laptop's NPU (Hexagon v81) work ahead of the CPU, through ggml's Hexagon backend as the GenieX CLI installs
it. It is off by default. It computes the recurrent and attention layers' input products for the next 512 tokens while the CPU works
on the 512 before, and the shared expert while the CPU runs the routed ones.

Tokens a second reading, medians, the NPU switched on and off between rounds of one run (`alternate=1`):

| Prompt | CPU (18 threads) | CPU (17) and NPU | |
|---|---|---|---|
| 900 | 656 | 685 | +4.5% |
| 3,988 | 616 | 639 | +3.7% |
| 8,103 | 598 | 639 | +6.9% |

- Alone, the NPU does about 8 T products a second on large matrices, 2 T on 64 tokens at a time (how routed experts come). Beside the
  busy CPU it does 4 to 5 T.
- The two input products fell from 174 to 52 us a token, but about half of that was lost: other steps slow down, as memory is shared
  and one core must stay free. With 18 reading threads the NPU's helper thread starves and reading falls to 360 a second.
- The shared expert gained only about 10 us of 450.
- Accuracy is the same: KL 0.088 against the exact reference (0.086 without), top choice 531 of 600 (530).
- It takes about 1.3 GB more memory.

About the backend: a graph is only queued until someone waits for it, so a helper thread waits. Its NPU side takes at most 64
buffers and dies at the next one, so all weights are in one. If it fails, it ends the whole process.

Not measured: battery use, writing with `npu=1`, very long chats. Not tried: the busiest routed experts on the NPU.

## The x86 version (Ryzen 5 6600H, Linux, 2026-12-13)

Six Zen 3+ cores at 3.2 GHz (boost off), AVX2 without VNNI. Medians or ranges of several runs:

- Reading 86 to 93 tokens a second, writing 14 without drafts and 18 to 19 with them. A pass of 1 to 4 tokens takes 71, 81, 91 and 97 ms.
- **Writing waits for memory.** The dense int8 products run at about 48 GB/s. Fetching weights ahead of use changed nothing. The routed experts
  take 25 of 71 ms, at roughly 30 GB/s: the one place where something may be left.
- **Reading waits for the cores.** The kernels do 390 (int8) to 520 (4 bits) G products a second on 6 threads, and 12 threads do no more.
- 12 threads write slower than 6 (15 against 19) and run hotter; 5, 6 and 8 are equal.
- K-quants are multiplied without expanding them to int8: VPMADDUBSW wants one unsigned side, and theirs is. 8, 4 or 2 steps (4, 5, 6 bits) fit in
  16 bits before widening. One unpacked piece serves all of a batch's tokens.
- Reading and writing use the same kernels, so a block of 256, 512 or 1024 tokens gives the same last logits.

**The slow first prompt.** It read at 50 to 70 tokens a second instead of 93, and looked like the SSD. It was not: while loading, Linux kept
the model file's pages and swapped out 3.5 GB of the weights made from them; the first prompt brought them back. Each tensor's pages are now
released once it is copied (`Gguf::done`). Two wrong guesses came first (helper threads, the warm-up); sampling `/proc/<pid>/status` and
`/proc/vmstat` once a second showed it at once.

Also: a Linux thread inherits its parent's core pinning, so helper threads have to be moved off the engine's cores (`sys::aside`).

## Would a 4 GB graphics card help? (a test, no engine, 2026-12-14)

`tools/cardtest/split.c` (`gcc -O3 -march=native split.c -lcuda -lnvrtc -lpthread`) times the split that fits a laptop with 32 GB and a 4 GB
card: the dense int8 matrices on the card, the routed experts on the processor. ThinkPad P1 Gen 3 (i7-10750H, Quadro T2000 Max-Q), made-up
weights of the model's sizes:

- The dense part is 2.33 GB; 1.4 GB of the card stay free. A handover there and back takes 14 us, 40 of them a pass: no obstacle.
- Writing, one token a pass: card 17 ms (136 GB/s), processor 20 to 22 ms with 4 threads. Together 37 ms cold, 40 ms warm, against 71 ms for a
  whole pass on the Ryzen server.
- Reading, 512 at a time: card 1.46 ms a token, processor 1.8 (cold) to about 2.4 (mean of two minutes).
- Heat: after about 35 s the laptop lowers its own power and stays at 73 to 79 C; writing loses 6%. With 6 threads it reaches 97 to 98 C
  at once, for little gain: use 4.
- For comparison, llama.cpp b12973 on that laptop as it is used (16 GB, Unsloth's Q4_K_M, dense part on the card, experts mapped from the SSD):
  reading 48 to 53 tokens a second, writing 7 to 14 (mostly 11 to 12). Within a chat it fetches only 10 to 35 MB a token from the SSD: the
  experts in use mostly stay cached. A prompt of 3,000 to 6,000 tokens fetches 13 to 15 GB. It peaks at 99 C.
- Not in these times: attention, DeltaNet's other steps, choosing experts, drafts. The experts took 5 GB here, not their 20.5.

## The NVIDIA version (ThinkPad P1, 16 GB, 4 GB card, 2026-12-14)

The test above was right about the split, and wrong that 16 GB are too few. The experts' 22.5 GB lie in a file of their own, one record an expert, and
memory holds as many as fit (11.6 GB, about half). Everything below was measured with the processor held to 60% of its top clock (about 3 GHz).

| | first version | now | by |
|---|---|---|---|
| Reading 4k tokens | 126–146 | 340–348 | the card does the routed experts too, copied there in groups while it works on others |
| Writing, benchmark text | 23.6 | 30.3 | the card keeps the most used experts in whatever memory is idle between long passes |
| Writing, through the server | 15–16 | 24–26 | dropping experts by recent use as well as by use over time |
| A picture of 960 tokens | 24.5 s | 4.7 s | the vision tower on the card |
| A free engine after a client left | 17.5 s | 4.9 s | looking at the connection while waiting (all machines) |

- **Long passes** (64 tokens and more): each expert's tokens are sorted on the processor, groups of experts go to 2 x 24 places on the card by a second stream.
  Reading from the SSD runs at the disk's 3.6 GB/s already.
- **Short passes** (writing): the processor does the experts, the card those it has. Its kernels form the same integer sums and round the same way as
  `x86/kern.rs`, so what happens to be on the card changes no bit. `A16_HOT=0` turns this off to check it.
- **Keys and values** lie by position. Those that find no room on the card stay in the computer's memory, and unused ones lend their place to experts. So a
  64k or 128k context costs an ordinary chat next to nothing (28.8 against 30.3).
- **The experts to drop**: counting use with a long memory alone kept old favourites and fetched 118 MB a pass. Two scores, one that halves every
  10 passes, brought it to about 42 (by a simulation on recorded traces). An expert on the card is the first to leave the computer's memory.
- **Memory is the limit** for writing: 36 GB/s with 4 threads, 37 with 6. More threads only heat.
- **Heat**: at full clock the processor jumps past 95 C within a fraction of a second, too fast for a program that looks and rests. With the lower clock the
  hottest was 83 C in all the server's tests. Without it, `heat=` is all there is, and that has not been tested at length.
- **The tower on the card** differs from the processor's by 0.25% (f32 against f16 in places). The weights are read two blocks ahead.
- **The laptop's power limit** explains most of what looked like long chats being slow. When a sensor on the board nears 75 C, the firmware lowers the processor's
  long-term limit (`/sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw`) from 35 to 15 and then 5 W, and leaves it there after cooling. At 5 W the
  clock falls to 1.1 GHz: the same text was written at 15.5 tokens a second, against 28.8. Switching `platform_profile` off and on brings it back;
  `tools/thinkpad` has a timer that does so once the laptop is cool. Look at this limit before any measurement there.
- **Two laptops, hot** (Mistral 5 Nano, 2026-12-23): about 31 tokens a second cool, 23 after some 90 seconds without a break, 15 with the ThinkPad at 5 W. The slower laptop sets the pace. First it is the
  Dell: 100 C, then `thermald` holds it to 16 to 18 W and 1.2 to 1.4 GHz. The ThinkPad stays at 15 W and 2.1 GHz unless its board gets too hot (`heat::board` rests before that). Which sensor brings the
  5 W is not known: SEN8 stood at 88 and SEN0 at 83 without it, SEN2 never went over 75 while it was watched. Waiting threads that sleep 5 us at a time instead of spinning gave nothing: 22 against 23.
  So measure from the same heat, and in turns: a run from cold says little about a long reply.
  In the owner's chat, warm, writing stayed at 16 to 22 from 36,000 to 47,000 tokens of context, and mostly at 15 to 20 up to 64,800.
  To tell heat from text, look at the time of a pass: 60 to 70 ms cool, 100 to 140 warm. Tokens a pass follow the drafts (1.8 with 45% of them right, 2.8 with 69%).
  Twelve minutes of rest were not enough: the Dell was still held to 16 W, with its processor at 77 C.
- **Keys in the computer's memory**: the card read them 16 bytes at a time. With 128 (`keyf`) a one-token pass at 59k went from 54 to 52 ms, a four-token one from
  136 to 128, with the same bits. With the limit at 15 W or more, 59k tokens of context write at 23 to 25, not the 15 measured first.
- **A trap**: the engine is a process of the launcher's, and once outlived it. Two models then filled the memory, and Linux ended one. Now the engine
  follows its launcher (`launcher=`), and refuses to start with less than 5 GB free.

## Would the server's built-in graphics help reading? (a test, no engine, 2026-12-14)

`tools/radeontest` multiplies int8 matrices of the model's size with Vulkan (`glslc --target-env=vulkan1.3 -O -DK=8 mm.comp -o mm.spv; gcc -O2 vk.c -o vk -lvulkan;
./vk mm.spv 30 512`) on the Ryzen 5 6600H's Radeon (6 units, 1.9 GHz). Sums checked against plain ones.

- 761 G products a second, against 390 on the six cores. Beside the engine reading a 4k prompt it still does 720 to 743, and the engine still reads at 87 to 89.
- Where a token's 11.1 ms of reading go there: the dense products 5.8, the experts 3.5, attention's core 0.8, the rest 1.1.
- So by calculation: each dense product shared by both, about 135 tokens a second; the experts shared too, 150 to 190 (213 with nothing lost).
  Not tested: 4-bit experts on it, the many small handovers (about 480 a block), weights shared in the engine's own layout.
- Heat: both at work settle at 88 C and about 46 W after 100 s, against 75 to 77 C; the graphics clock then falls by about a tenth.
- Larger pieces, reading without shared memory, or 128 threads a group were all slower.
- Writing would not gain: it waits for the memory both share.

## The server's built-in graphics helps reading (2026-12-14)

Ryzen 5 6600H, Radeon 660M, Mesa 26.2.4; the 3,988-token prompt, the same bits throughout (logits, 300 written tokens, 600 rows of logits with the chip on and off):

| | tokens a second | us a token: dense products, experts |
|---|---|---|
| the processor alone, 256 at a time | 85 | 5,900, 3,830 |
| dense products shared | 120 | 2,690, 3,820 |
| experts shared in about half the layers, the shared expert in all | 139 | 2,560, 2,840 |
| the same, 512 at a time | 148 | 2,220, 2,660 |

- Through the server: 16k tokens at 142, 53k at 135. Writing is the processor's alone and about 1 to 3% slower than before (weights in 4 KB pages). At 24,000 tokens
  read in a row: 82 C, about 32 W, no slowdown. `heat=72` held 72 C at 106 tokens a second.
- **Whose memory**: with 8 GB of the program's own memory shared (`VK_EXT_external_memory_host`), handing over an empty job took 6.1 ms, as the kernel walks
  its pages each time; with the driver's memory 13 us, and 25 us until its mark is seen. The processor reads the driver's about 10% slower in one thread.
- **A trap that froze the machine**: with all experts in the driver's memory (about 22 GB) it stopped answering and had to be restarted. The chip claimed 25.8 GB (`amdgpu.gttsize`),
  but the kernel's own limit (`ttm.pages_limit`) was 16.4. Now the engine stays below 0.8 of the smaller one.
- **Rounding**: RADV's division is a step off now and then, and it merges steps around `fma` although the source says `precise`. Such a fault
  showed in one of some 30,000 vectors. What works: quotients worked out in integers, and numbers passed through an xor with a zero it does not know.
- A build without `.cargo/config.toml` runs, but so slowly that it looks stuck: the vector instructions are then calls.

## Experts on the SSD without a card (2026-12-19)

The server with `ram=`: layers whose experts the graphics chip holds (about 18) stay whole, the others' go through the NVIDIA version's cache and file.
Its SSD reads 1.3 GB/s. 3988 tokens read, 300 written, second round; the same bits each time:

| | reading | writing | not in memory when asked for | least free |
|---|---|---|---|---|
| all in memory, block 512 | 151 | 18.8 | | 3.8 to 4.0 GB |
| `ram=17`, block 512 | 139 | 17.2 | 1.4% | 9.0 GB |
| `ram=17`, block 1024 | 153 | 17.5 | 1.1% | 8.8 GB |
| `ram=17`, block 2048 | 153 | 18.0 | 0.9% | 8.5 GB |
| `ram=15`, block 2048 | 153 | 17.1 | 2.2% | 10.4 GB |

- **What goes in a long pass**: such a pass needs nearly all experts of every layer, in turn. By the least-used rule the layers not yet reached
  look least used, so just what is needed next would go. `want_long` instead takes the slots of the layer whose next turn is furthest away (the one just done),
  and reads the next layer's missing experts while this one is worked on. (By reasoning: the old rule was not measured here. The NVIDIA version still
  uses it and reads 15.6 GB for 4k tokens; the new one may help there.)
- Small blocks read the same experts from the SSD more often: 47 GB for this text at 512, 28 at 1024, 14 at 2048.
- In a chat through the server writing lost more (23.6 to 20.3, one prompt each) than on the benchmark text.

## Muse Glimmer 1.5, a dense 30B model (2026-12-20)

- **Memory sets the pace**: one token's pass reads 13.4 GB and takes 91 ms (about 150 GB/s). Twelve tokens take about 110 to 120 ms, sixteen 125 to 140, thirty-two
  240. So a pass should check as many guesses as are likely enough, and a chain of them is not the best shape: a tree by likelihood is.
- The drafter's own likelihoods are close to what happens (guesses it gave 0.35 were right 0.3 to 0.4 of the time, 0.98 about 0.93), so they can decide the tree's size.
- Tokens a pass: story 2.6, explanation 3.9, code 6.6, a logic puzzle 8.2. A draft costs 21 ms.
- Copying what followed the same tokens earlier in the chat: printing a file again with a name changed took 23 passes instead of 30 for 400 tokens; other prompts are unchanged.
- Heat: the same 700 tokens took 25.6, 26.5 and 32.2 s in runs close together. Fewer threads did not help.
- An agent's turns kept little of the last reply: the model writes tools as `name.name` and does not always cut text as the tokenizer would. Taking
  the tokens read already wherever the new prompt has the same text keeps them all.
- At 20k tokens attention costs a pass of 16 about 56 ms (9 at 1k), close to the processor's arithmetic, not its memory.
- Fetching weights ahead by hand made passes of 8 and more vectors slower; the processor's own fetching is better.

## Mistral 5 Nano in long chats (two laptops, 2026-12-24)

The card's work at 62,000 tokens, each kernel timed by itself (`A16_LAPS=2`, the Dell), in ms; before and after:

| | 256 tokens read | a written pass (1 to 4 tokens) |
|---|---|---|
| Index keys of all positions (`nscore`) | 407 / 196 | 5.1 / 5.2 |
| The best 2,048 (`npick`) | 68 / 57 | 3.3 / 1.8 |
| Their keys and values, bringing them included | 462 / 84 | 6.3 / 3.3 |
| All kernels | 1,715 / 1,038 | 46.9 / 42.6 |

- Before, each token read its far positions over PCIe by itself. A pass's tokens mostly want the same ones, and so does the next pass.
- The scan of the index keys was held up by reading the block's shared memory, not by the arithmetic or the card's memory: more tokens a block changed nothing, four positions a thread gave 10%. What helped: a quarter of
  the channels at a time, so that 128 positions and 16 tokens fit, with eight pairs a thread. The sums keep their order, so the bits are the same.
- 1,024 threads choose faster for a few tokens (one block each), 256 for many.
- As far positions became cheap, fewer near ones leave the cards more room: at 62,000 tokens they do 21% of the experts' work instead of 13% (hot, writing 21.5 against 20.2 tok/s).
- Not done: the index in 8 bits with exact scores for the close ones, as for Qwen4. For writing it could save at most about 4 ms of some 110 a pass.

## Mistral 5 Nano reads up to 2,048 tokens together (two laptops, 2026-12-25)

Tokens read a second, the same text, the same bits (logits and the tokens written after it):

| Read | before | after |
|---|---|---|
| 4,400 tokens from the start, cool | 139 | 276 |
| 58,000 from the start | not measured | 228 (254.6 s) |
| 4,196 after 58,000 | 121 | 227 |
| 34,300 after 58,000, both laptops hot (14 to 18 W) | 86 | 187 |

Writing is as before.

- Most of the time went into sending experts to the cards: each 256 tokens asked for about half of all experts again. Of some 7 ms a token (4,400 tokens, cool), "choose", which holds this copying, had 3.3; now 0.4.
  The idea came from strata-c2-lite (large reading batches, each layer's experts sent once); no code was taken.
- The larger passes alone gave 139 to 229. New kernels gave the rest. Jobs of eight tokens in place of four, and four rows a thread, so that a token's numbers are read once for four rows (`nw1`, `nw2`): 50 experts with
  8 tokens each 4.2 to 2.5 ms, with 1 or 2 tokens up to 14% slower. The dense product in blocks of 128 tokens (`nm_128`): 3.4 to 2.9 ms; five other shapes were slower.
- **Turning a whole number into a float is slow on this card** (few units do it). A sum that starts at 0x4b400000 has the bits of the float 12582912 + sum while it stays within 22 bits, so a subtraction does it, exactly. It
  helped the experts, but not the dense product (2.99 against 2.91 ms).
- 4,096 tokens a pass gained nothing (197 against 211, hot; one run each). Nor did it help to give the processor less of the experts' work when hot (202 against 211), nor to read 240 tokens this way (65 against 79).
- Heat sets the pace now: after two minutes the Dell's processor runs at 800 MHz (14 W) and its card is at 83 degrees.

## Ideas not tried

- The server: a higher `ttm.pages_limit` (a boot setting) would let the chip share the experts of all layers: by calculation 160 to 170 tokens a second. That memory
  can't be swapped out, so other programs would have less to fall back on.

- The NVIDIA version: keeping the pools picked lately on the card in long chats. Little is left to gain: about 3 ms of a 52 ms pass.

- The x86 version: experts in the order they lie in memory, to come closer to the memory's speed when writing.

- Helper threads that expand experts for the SME threads while reading.
- bf16 keys and values (BFMMLA) for attention.
- A cheaper first pass over the output layer when writing.
- The laptop's GPU.
