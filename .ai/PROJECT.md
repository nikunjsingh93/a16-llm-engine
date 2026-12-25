# Project Knowledge

Lasting knowledge. What is going on right now is in [HANDOFF.md](HANDOFF.md).

## Overview

An inference engine for Qwen4-35B-A3B (Q4 GGUF) on an ASUS Zenbook A16, written from scratch to be as fast as possible there.
It has a local server with a chat page and an OpenAI-style API. Since 2026-12-13 it also runs on an x86-64 Linux server (Ryzen 5 6600H, AVX2),
and since 2026-12-14 on Linux laptops with a 4 GB NVIDIA card (ThinkPad P1, 16 GB). On the server the processor's built-in graphics (Radeon, through
Vulkan) helps reading. Since 2026-12-14 it also runs the image transformer of Ideogram 4.6 dev on the Zenbook, and since 2026-12-16 Z-Image-Turbo's (`a16 draw`, below).
Since 2026-12-20 the Zenbook also runs a second language model, Muse Glimmer 1.5 30B ("Muse Glimmer", below).
Since 2026-12-21 the launcher on the two NVIDIA laptops (ThinkPad P1; Dell Precision 5550, 32 GB) also makes and edits pictures, with stable-diffusion.cpp
("Pictures through the launcher", below).

## Technology Stack

- Rust 2024 edition, no crates, `aarch64-pc-windows-msvc`, `target-cpu=native`. NEON intrinsics and inline assembly (SME,
  i8mm, f16).
- Chat page: one HTML file with plain JavaScript, built into the program.
- No database. The model is read from its GGUF files.
- Test scripts: Bash (Git Bash) and Python's standard library. `scripts/compare.sh` also needs Node and ToRc.

## Project Structure

| | |
|---|---|
| `src/main.rs` | commands: `serve`, `run` (speed, logits dumps), `kl`, `tok`, `pool`, `kern` |
| `src/serve.rs`, `page.html` | HTTP server, sampling, streaming, stop strings; the chat page |
| `src/chat.rs`, `tok.rs`, `uniflags.rs`, `json.rs` | chat format and tool calls; tokenizer; Unicode table; JSON |
| `src/run.rs` | `Runner`: reading prompts, kept states, drafting and verification |
| `src/model.rs` | the forward pass, `State`, buffers, experts, n-grams, the draft block, `commit` |
| `src/delta.rs`, `attn.rs` | DeltaNet in blocks of 16 tokens; attention kernels |
| `src/kern.rs` | weight layouts, matrix kernels (SME, SMMLA, SDOT), rounding to int8 |
| `src/vision.rs`, `image.rs` | the vision tower; JPEG and PNG decoding, resizing, base64 |
| `src/dit.rs` | the blocks both image transformers share: products, attention, norms, working memory |
| `src/ideogram.rs`, `zimage.rs` | what goes in and comes out of each: Ideogram 4.6 dev, Z-Image-Turbo |
| `src/draw.rs`, `lora.rs`, `npy.rs` | the command (`a16 draw run`, `serve`, `cmp`); add-ons (LoRA); .npy files |
| `scripts/ideogram-draw.py`, `ideogram-check.py` | a picture from a prompt (with stable-diffusion.cpp's `sd-cli`); the transformer in plain numpy |
| `src/glimmer.rs`, `q4.rs`, `bfatt.rs` | Muse Glimmer 1.5 (ARM only): the forward pass; its 4-bit products; its attention in bf16 |
| `src/dflash.rs`, `glimrun.rs` | its drafter; reading, the tree of guesses, writing, `a16 glimmer` |
| `src/glimchat.rs`, `glimeye.rs` | its chat format and side of the server; its vision tower |
| `src/nano.rs`, `b32.rs`, `src/gpu/nano.rs`, `nano.cu` | Mistral 5 Nano (NVIDIA laptops only): the forward pass and `a16 nano`; its products; its layers on the card |
| `src/gpu/pair.rs`, `src/nanochat.rs` | Nano on two laptops; its chat format and side of the server |
| `src/gate.rs`, `paint.rs`, `song.rs` | the launcher; pictures on request through stable-diffusion.cpp, songs through acestep.cpp |
| `src/load.rs`, `gguf.rs` | weights into this engine's layout; the GGUF reader |
| `src/pool.rs`, `sys.rs`, `linux.rs` | pinned threads and barriers; Windows calls; the same for Linux |
| `src/arm`, `src/x86` | the kernels of `kern`, `attn`, `delta` and `vision` for each processor, under the same names |
| `src/gpu`, `src/nogpu.rs`, `build.rs` | the NVIDIA version (below); its stand-in elsewhere; the `gpu` switch, on for x86-64 Linux |
| `src/radeon` | the built-in Radeon's share of long passes (below) |
| `start.sh`, `settings-linux.txt`, `settings-nvidia.txt` | starting the server on Linux, without and with a card |
| `tools/cardtest`, `tools/radeontest` | the tests of a card's and of a built-in chip's speed that came before |
| `tools/exact` | an early copy of the engine that can compute without 8-bit rounding: the reference for accuracy |
| `tools/probe` | a benchmark of the machine (one file, `rustc -O -Ctarget-cpu=native`) |
| `tests/tokens`, `tests/text` | token files (int32) and a long text |
| `tests/pictures` | small pictures of each kind, and their pixels as Pillow reads them (`cargo test`) |
| `results`, `docs/FINDINGS.md` | raw measurements; what was learned |

## Architecture

**Model** (GGUF architecture `qwen4exp`): 40 layers and a draft block (`blk.40`), width 2048, four residual streams mixed
before each block (hyper-connections), vocabulary 248,320. Every fourth layer is sparse attention, the rest Gated DeltaNet. Each
layer has 256 experts, 8 used a token, and a shared one. An n-gram table lookup joins at layer 1.

**Muse Glimmer 1.5 30B** (since 2026-12-20, Zenbook only; `serve` picks it by the GGUF's architecture `muse-glimmer`). A dense model: 52
layers, width 6656, feed-forward 19968, 32 query and 2 key heads of 128, vocabulary 202,048. Three of four layers see a window of 2,048
tokens and use positions; every fourth sees everything and has none. The files are Meta's own INT4 (trained at 4 bits) in Q4_K: model,
`dflash...` (drafter) and `mmproj...` (vision), the last two found beside the model by name. It shares the pool, the GGUF reader,
the server's HTTP side and the vision tiles with Qwen4, but no kernel was changed for it.
- `q4.rs`: every 256 columns have one step and one offset, so the weights keep their 4 bits, 16 rows by 256 columns a strip. `few` (up to 32
  vectors, writing) gives the same bits whatever else is in the pass; `many` (reading) makes strips int8 first. Writing is bound by
  memory: about 13.4 GB a pass, 91 ms for one token and about 120 for 12, so **many guesses a pass is what makes it fast**.
- `forward(.., ways, ..)`: a pass may hold a tree; each token names its ancestors, and nothing is kept until `keep`. All positions' keys and
  values are stored, so going back is setting `pos` (no kept states as for Qwen4). About 53 KB a token.
- The drafter (DFlash-2) reads the inputs of layers 2, 14, 26, 38 and 50 and guesses 15 places at once, 16 candidates each, with how likely
  each follows each. `Tree::grow` takes the likeliest ways first and stops where tokens a second would fall, by the measured pass time.
  A place earlier in the chat where the same tokens stood adds its continuation (`again`), past 15 tokens too.
  The reply's tokens are always picked from the model's own logits, so drafts do not change them.
- Chat: every message names whom it is for (`to=self` thinking, `to=user`, `to=<tool>`). `off` as effort answers at once (with tools: effort low).
- Vision: the weights stay in the file; about 6.5 s for a picture of 1,000 tokens, then nothing for the same picture again.
- Not for it: `a16 gate` says Qwen4's name in `/v1/models`; x86 and cards do not run it.
- Checks: `a16 glimmer <gguf> tokens=<int32 file> [gen=] [guesses=0..31] [dump= from= step=1..32] [sizes=n]`; the environment `A16_EXACT=1` computes the products
  without rounding. Expected: `dump` with step 1, 3, 7, 20 and 32 the same bytes; the same "first ids" hash for any `guesses`.
  Against llama.cpp on 512 positions: exact 508 the same best token, this engine 493 (KL to the exact one 0.008).
- Tried, no gain: fetching strips ahead in `few` (slower from 8 vectors on), work items of 16 or 32 rows, 14, 16 or 17 threads.

**Pictures through the launcher** (asked for on 2026-12-21; `src/paint.rs`, `picture` in `src/gate.rs`; off unless `klein`, `flux3` or `zimage` is set). The launcher
reads each chat request; if the last user message asks for a picture (fixed phrases, no model: `want`), it ends the engine once it is idle, holds its lock so
that nothing loads meanwhile, and runs `sd-cli`. Size, shape and model's name are taken out of the prompt. The reply is a chat reply with
`![picture](<host>/images/<32 hex>.png)`, steps as `reasoning_content`. The link needs no key (its name cannot be guessed). A later "make it ..." finds the link
in the history; FLUX.2 Klein edits unless FLUX.3 is asked for ("use flux 3"), Z-Image cannot. JoltDesk depends on this format,
and on the lines `Step 2 of 4, about 40 s left` (no time after the first step; before it `Making the picture.` or `Editing the picture.`). `sd-cli` takes `-p <text>`, not `--prompt=`.
Default 1024 with a 3:2 shape. Measured on the laptops (T2000 4 GB, Vulkan, Q4_K files, 3:2 unless said): Klein 512 in 21 s (42 with the files not in
memory yet), 1024 in 81 s, 1536 in 233 s, 1792 in 350 s; an edit at 1024 in 157 to 190 s; Z-Image 1024 in 194 s, 1536 in 549 s. 2048 does not fit (its
attention needs 3.9 GB; `--attn-type flash` changes nothing), so `MOST` is 1792 for the picture and its inputs together; inputs are shrunk to 1024.
**FLUX.3 Klein** (2026-12-22; Q4_K, 5.6B, Qwen3-VL 4B as text model, FLUX.2's decoder, 16 steps, 3.4 GB of the card, 6 to 7 GB of memory): 512 in 51 to 55 s, 1024 in 276 s,
1536 in 888 s, an edit at 512 in 105 to 113 s, at 1024 x 1024 in 684 s (FLUX.2 Klein: 157 s, as good). Better light and skin than the other two; words right at 1024, with some
nonsense in small print. So FLUX.2 Klein stays the default. A picture is given up after 45 minutes (`MINUTES`).
**Larger pictures** (`enlarge`, setting `upscaler`: RealESRGAN_x4plus.pth, `sd-cli -M upscale`, crashes with the Zenbook's OpenCL): always four times, of at most 2048, then shrunk
to the size asked for; a shrunk one is written as an uncompressed PNG (2048 x 1365: 8 MB, 3840 x 2560: 29 MB). From 512: 23 s, from 1024: 95 s, from 2048 (the most): 265 s; at 4k small things look painted. Its tiles are told as ten steps.
Without the setting, "make it 2k" has Klein redraw it: 342 s, 1808 x 1200, and the colours change. A new picture at 2048 x 1152 with Klein: 199 s.
Steps count only between `sampling started` and `sample completed`: the decoder's tiles are printed the same way, and may be 16 too.
`sd-cli` ends a step's line with ESC[K and sends the line break only with the next step.

**Songs through the launcher** (asked for on 2026-12-24; `src/song.rs`, `sing` in `src/gate.rs`; off unless `acestep` is set, with `ace`, `acedevice`, `songs`, `acelong`, `acefit`). Asked for with fixed phrases, as
pictures are (`want`; a picture is looked for first). "Write a song" is left to the engine: its words alone may be meant. Four ways:
- a song: the engine (the model the request names) writes title, style, language, tempo, key and words (`ask`, `sheet`), then is unloaded, and `ace-lm` and `ace-synth` run one after the other;
- music, a tune, "instrumental", "no vocals": no engine, `lyrics` is `[Instrumental]`, 2 minutes unless a length is named;
- words in the message (after a line ending in "lyrics:", or from the first `[Verse]` on): no engine. A style of eight words or more is kept, with "96 BPM" and "G major" if they are in it; a shorter one is filled out by the planner, which may change it;
- "make it slower" right after a song: the engine rewrites the last reply. It is a new recording, not the same one changed.

**Two models** (2026-12-25): `acestep` makes songs up to `acefit` seconds (225), the smaller one in `acelong` the longer ones, up to 10 minutes (`LONGEST`; without `acelong` 4 is the most, `MOST`). "A longer song", "a long song", "make it
longer" and "extend it" always go to the smaller one: 6 minutes, or half as long again as the last song if that is more, unless a length is named. On the laptops: XL Turbo Q5_K_M (Dell `acefit = 240`, ThinkPad 225, as 4:00 does not
fit there), and the 2B Turbo Q8_0. The reply says which: `ACE-Step 1.5 XL, ...` or `ACE-Step 1.5, ...`. The engine writes at most 17 parts (68 lines). ACE-Step only sings: speech is not made.

Reply: `[song](<host>/audio/<32 hex>.mp3)`, then `ACE-Step 1.5, 1:30, 57 s`, `**title**`, `Style: ...`, `Tempo: 96, G major`, the words (two spaces at each line's end). Thinking: `Writing the song.`, `Making the song.`,
`Step 3 of 10, about 45 s left` (tenths of the work; numbers may be skipped). `GET /audio/<id>.mp3` needs no key and answers with the whole file (no ranges). JoltDesk is to rely on this.
Why the engine writes: ACE-Step's own planner (1.7B) ignored the request (`lm_mode` inspire: a dog in the snow came out in Russian, a lost truck in French about one Nicolas). Asked for a number of lines, Qwen4 wrote twice as
many; it keeps to named parts of four lines. Length without a wish: 5 s a line and 10 more, at least 45 s.
Measured (T2000, Vulkan, Q8_0): 30 s of song in 20 s, 1:00 in 36, 1:30 in 57, 3:40 in 114; the words before that take 40 to 45 s with loading. `--max-seq 4096` in place of 8,192: 3.0 GB of the card for the planner, not 3.7, and
48 codes a second, not 40. `ace-understand` needs `--vae-chunk 256 --max-seq 5120` on 4 GB.
XL Turbo (2026-12-25; on both laptops, Q5_K_M), sound only, on the Dell: 1:30 in 64 s (Q4_K_M 50, the 2B model 31), 4:00 in 150 s (135, 81). Most of the card used, 5-bit: 3,149 MiB at 1:30, 3,482 at 3:00, 3,595 at 3:30, 3,707 at
4:00; 4-bit at 4:00 3,268. The driver keeps 380 of the 4,096 for itself, so about 3,710 are there. Over that Vulkan does not fail: it uses system memory, and a step takes ten times as long. On the ThinkPad a stopped
`ace-synth` can hold the card for 15 s and more (over a minute after such a spill): wait until it is empty before measuring again. A folder may hold one transformer only: the programs take the first they find.
The 2B model at 6:00: 182 s on the Dell, 199 s on the ThinkPad; 8:00 in 279 s (2,958 MiB, planner 3,039); 10:00 in 323 s (3,248 MiB, planner 3,282 with `--max-seq 5120`; the launcher gives 6144 past 4 minutes, as 4096 is too
little for 3,100 and the words).

**Local Image Studio**, the owner's image app that uses `a16 draw`, is in its own public repository,
`nikunjsingh93/local-image-studio` (since 2026-12-15): `studio.py` (the server, its sd-cli scripts), `assets/` (the page, the
editor and brush), and since 2026-12-15 a desktop app (Tauri, in its `desktop/`) that shows the page in its own window and is
installed into a folder of its own; the older browser launcher (`Launcher.cs`) still works. Models, `sd-cli` and `a16.exe` are not
in that repository; since 2026-12-15 the app carries its engines in its own `engines` folder and in its release zip, so a new a16
build is copied there (the studio's `desktop/package.ps1 -Engines`). The studio uses a16 only on processors with SME, since
this build (`target-cpu=native` on an X2) uses SME and SVE unconditionally. `scripts/ideogram-draw.py` still expects a folder with
`engine/sd-cli.exe`, `weights/` and `loras/`: on the owner's laptop that layout is gone, so make one (links or copies) to use it. It keeps a16 loaded with `a16 draw serve`
(`run_kept` in `studio.py`), so a change to serve's or run's settings, or to their `ready`, `step n/m`, `done` and `error:` lines,
must be matched there. Keep its details out of this public repository.

**Ideogram 4.6 dev** (asked for on 2026-12-14; ARM only). Only the denoising steps run here: `sd-cli` (stable-diffusion.cpp, DGL scripts)
encodes the prompt with Qwen3-VL 8B and makes the noise and the sigmas (logit-normal), then decodes with the VAE; `scripts/ideogram-draw.py`
joins the three. One stream of 34 equal blocks, width 4608, 18 heads of 256, MLP 12288 (SwiGLU), adaLN (scale and tanh gate, no shift);
a token is 16 x 16 pixels, the prompt's tokens first. Rope not interleaved, theta 5e6, axes t/h/w for the first 60 frequencies. Weights
Q4_K and Q8_0 go to int8 (`W8`); the 2-step add-on (LoRA, rank 32 on q, k, v and o) is added in f32 first. Products: `kern::mul_strips`
(NEON a 512-column strip at a time, to keep the weights in L1; a16's own `mul` keeps its order of additions). Attention: f16 on the SME
units with the vision tower's `tile`, `pack`, `put2` and `softmax`. `exact=1` does the products in f32 (attention stays f16).

Editing (`ref=`): the photo's latent [128][h][w] becomes tokens of 4 x 4 autoencoder cells (2 x 2 of the latent's) through
`ref_latent_proj`, placed after the prompt's, with the indicator of the prompt (0) and `reference_latent_indicator` 1; rope (n, n + y,
n + x) with n the prompt's length. One step at 512 agrees with sd-cli's `predictor(..., ref_latents = [...])` at cosine 0.9994 (no
photo: 0.39; the channels in the other order: 0.48). The text encoder takes no picture for this family. Without `ref=` the bits are
the same as before.

**Z-Image-Turbo** (asked for on 2026-12-16; ARM only). `sd-cli` reads the prompt (Qwen3 4B, under 1 s), makes the noise and the sigmas
(`discrete`) and decodes. Width 3840, 30 heads of 128, MLP 10240, the same block as Ideogram's. Tokens are 2 x 2 latent cells (16 channels,
channel fastest), prompt first; both parts are filled to 32 tokens with learned padding. Two blocks refine the prompt alone (no time, so once a
picture), two the picture alone, then 30 over both. Time goes in as 1000 (1 - sigma), straight into each block's adaLN (no silu before it;
the last layer has one). Rope: neighbouring channels are turned, theta 256, axes 32/48/48; prompt token i at (i + 1, 0, 0), the picture at
(prompt + 1, y, x), padding of the picture at 0. Queries' and keys' norm adds 1e-6, not 1e-5. 3840 is no multiple of `SEG` (512), so
products take 4096 columns, the last 256 zeros. One step at 512, relative difference: `exact=1` against sd-cli's GPU 0.015, int8
0.046, two planes 0.020; sd-cli's GPU against its CPU 0.033. Six steps: the pictures look alike, int8 as good as two planes (2.67 s a step
against 1.47).

**Attention by parts** (2026-12-16): the keys are taken in parts of at most 40 x 32 tokens, four groups of 32 queries at once, each part
with its own softmax, joined by `add` (dit.rs). Up to 1280 tokens there is one part and the bits are as before. At 2048 x 1536 Z-Image's
attention went from 28.4 to 20.4 s a step, Ideogram's from 33 to 24; at 1024 no difference. It now grows with the square of the tokens.
Ideogram at 1024, two planes, against `exact=1`: 0.0128 before and after. Parts of 32 to 64 and 2 to 8 groups: the same speed.

**Add-ons** (`lora.rs`): names are compared without the trainer's prefix, in small letters, `_` for `.`; to_q, to_k and to_v go to rows of the
one qkv matrix; scale = strength x alpha / rank. They also apply to the adaLN and (Z-Image) the embedding matrices. Checked at 512 with made-up
files: the change to one step agrees with sd-cli's at cosine 0.98 (diffusers names, all matrices) and 0.96 (qkv as one); kohya names with
alpha give the same bytes as the same weights under diffusers names (sd-cli skips kohya's split q, k, v for this model). Not tried with a
real downloaded LoRA for Z-Image.

Ideogram reference (512 x 512, 66 prompt tokens, seed 42; files in no commit): one step agrees with stable-diffusion.cpp at cosine 0.9996
(its own GPU and CPU runs: 0.9998). After 12 steps, relative difference from `exact=1`: int8 0.34, two planes 0.28, stable-diffusion.cpp
0.22; the pictures look alike. Speed: 2.3 to 2.7 s a step (sd-cli on the Adreno: 7.5 s); SME alone 3.3 TMAC/s, NEON 3.6, together 4.2,
about 4.8 with strips. Smaller token blocks were slower.

2026-12-15: `mul_strips` gives SME's 32 x 32 blocks to `sme_32x32_raw`: streaming mode only multiplies and stores each segment's
int32 sums, and NEON converts, scales and adds them afterwards, the same operations in the same order (the same bytes: one step and
the add-on's 2 steps at 1024, an 8-step edit at 512; `accuracy.sh` as recorded). The readout's plain vector instructions are slow in
streaming mode. SME alone (3 threads, 512): 2.9 to 3.6 TMAC/s; all threads: the products about 9 % faster at 1024, a step 9.6 s.
Tried, no gain: unrolling the SME loop by two; work items of 64 or 128 rows (`ROWS`). Attention (2.6 s at 1024) is 5.4 TMAC of f16
a step, about 2 T/s on the SME units, near their limit; all 18 threads help (0.19 s at 512, against 0.42 s with the 3 SME threads).
NEON in strips now puts its 32-row strip of one segment in SMMLA's order once (`zip_panel`, 16 KB on the stack) and reuses it for
every group of vectors (`neon_16x16z`): the same products in the same order, the products 4 to 5 % faster at 1024 (6.53 against
6.83 s a step), without the second copy of the weights (about 9 GB) that doing it at load would take.

`a16 draw serve model= [lora= [strength=]]... [idle=s]` keeps the model loaded and takes jobs on its input (a line each, settings apart by
tabs), answering `done` or `error: ...`; it ends at the input's end or after `idle` seconds without a job. Loading takes about 2 s
(1.9 s with the add-on), which is what it saves; the outputs are the same bytes as `run`'s. At 1024 it holds about 15 GB.

At 2048 x 1536 (12,320 tokens, 2026-12-16): 45 s a step, attention 24 of it (57 and 33 before it went by parts). At 1024 x 1024 (4162 tokens): 10.2 s a step (attention 2.6 of it), one step agrees with sd-cli at cosine 0.9997; 2 steps with
the add-on 22 s. sd-cli on the Adreno takes 94 s a step there. Decoding (sd-cli, GPU) takes about 70 s whole, 19 s with
`conv_direct_mode = "on"` (pixels within 1 in 255, PSNR 69); tiled, 48 s but with shifted colours. Flash attention in the VAE: 71 s. sd-cli on the CPU: 239 s. Not run at 2048.

**Tensor types the loader takes**: experts Q4_K, Q5_K, Q6_K or Q8_0; the n-gram table Q5_0, 128 wide; the dense matrices are
turned into int8 (Q8_0 in the tested file). Other types stop with a panic.

**Sparse attention**: positions are grouped in pools of 4. A token attends to its 512 best pools and the 0 to 3 positions after
the last whole pool. Up to 2,048 tokens that is everything, so **this path differs only past 2,048 tokens**. Pools are scored in
8 bits first (`rough_scores`); `pick` scores exactly those that may be among the best, so the choice is the f32 one.

**Threads**: 18, pinned. `pool.run` starts one function on all threads for a whole forward pass; inside it they meet at
spinning barriers and take items from a shared counter (`each`). Threads 0 to 2 own the three clusters' SME units. Idle
threads spin 5 ms, then park.

**Two paths**: passes of 1 to 4 tokens (`SMALL`, writing) use vector kernels on the Q4 weights; longer ones (reading) expand
experts to int8 and use matrix kernels. They round differently, so their results differ a little: a
greedy follow-up can differ in a near-tie from the same chat read afresh. Within one path the number
of tokens a pass takes must not change a bit.

**A chat request**: `serve::conn` parses it, a queue hands it to the one model thread, `chat::prompt` makes tokens,
`Runner::prompt` goes on from the longest kept state, `Runner::write` runs passes (drafts, one check, `commit`), and the
text goes back through a channel. A closed connection stops the work.

**Pictures**: `serve` takes them as data URLs only (it opens no files and fetches nothing), decodes them, and sizes them to whole
cells of 32 x 32 pixels (`vision::fit`, 64 to `most` tokens). `Runner::see` runs the tower, 27 blocks over 16 x 16 patches, or finds
the picture among those kept. Each of its rows becomes a token id from `PIC` (2^31) up, unique to the picture, so a kept state is
never reused for another picture. `State::look` finds the spans: in them the rotary position has a time, a height and a width
(11, 11 and 10 of the 32 pairs), and after them positions go on from the picture's longer side. The n-gram lookup sees
`<|image_pad|>` for each row.

**The tower's arithmetic**: f16 products on the SME units (FMOPA, widening, 2 pairs a step) into f32. All 18 threads use the three
units. The weights stay mapped in the projector file. Nothing is loaded until a picture comes.

**State**: DeltaNet's recurrent state can't be rolled back, so it is double-buffered for drafting and copied at prompt ends
(8 copies of about 66 MB). Keys and values are kept by position in f16.

**Memory**: about 24 GB. The 14 GB n-gram table stays on the SSD, mapped, with rows requested ahead; a low-priority thread also
reads it once into the system's file cache (`A16_WARM=0` turns that off).

With a 131,072 context the keys and values take up to about 4 GB more.

**Settings**: `settings.txt`, given as `settings=<file>` by `start.cmd`, is checked line by line (`settings` in `main.rs`; a new
setting needs its range there). The command line wins over it.

**Finding the model** (`start.cmd`, `scripts/common.sh`): `A16_MODEL`, else `*-00001-of-*.gguf` in the repository's folder (ignored by
Git), else `Documents\Models\Qwen4-35B-Atomic`.

**Environment**: `A16_MODEL`, `A16_WARM`, `TWO` (which second int8 planes are on; default 7, all).

## The x86-64 Linux version

- Shared code holds layouts and logic; `#[path]` modules named `arch` hold the kernels. Both kinds form the same integer sums from the same weight
  layout; rounding in f32 differs a little.
- On x86 there is one path: `mul` and `expert_batch` use the vector kernels too, on plain rows (`PACKED` is false, `Pk` is rows).
- 6 threads for reading and writing on cores 0, 2 .. 10 (`CORES`, `PT`, `DT` in `pool.rs`); helper threads go to the second hardware threads.
- No warm-up of the n-gram table there: 32 GB have no room for it, and its mapping is marked as read at scattered places.
- The loader releases each tensor's file pages once copied. Without that Linux swaps out weights (FINDINGS).
- `tools/exact` is ARM only: copy `short.f32` and `long.f32` from the Zenbook's `target/check` before `accuracy.sh`.
- `src/gate.rs` is the launcher (`a16 gate`, `start.sh`). It is a process of its own because `sys::alloc` never frees: unloading is ending the
  engine. The engine behind it still listens to 127.0.0.1 only, on a port the launcher picks; the launcher checks the key, or without one
  Host and Origin. It refuses to let other machines in without a key, and to load with less than 26 GB free (9 with an NVIDIA card).
- Expected from `accuracy.sh` there: KL 0.089 on both texts, the same bits for 1, 3 and 4 a pass, one hash for all draft settings.

**Some experts on the SSD** (`ram=`, GB; off by default; 2026-12-19): without an NVIDIA card `load::far_or` gives the Radeon whole layers while `vk::fits`, and loads
the others without their experts (`Kq::tab`). `model::far` makes a `gpu/cache.rs` cache for those, `model::fetch` asks it after `rank` in each layer. The draft block's
stay whole. The `.experts` file is the same as with a card; while it is made, `vk::aside` keeps the weights out of the driver's memory. `gate.rs` asks for
less free memory by what `ram` leaves out. Passes of more than 4 tokens use `want_long` (FINDINGS). Check after changes: `accuracy.sh` with `ram=17`, the same dumps as without.

## The NVIDIA version

Part of the x86-64 Linux build; used if the driver is there and the card fits (`a16 card` ends with 0). `card=off` leaves it out.

- `gpu/cuda.rs`: the driver's functions, opened at run time; streams, copies, times a kernel (`A16_LAPS=2`). `kernels.cu` is compiled to `kernels.ptx`
  by `scripts/ptx.sh` (needs `nvcc`); the PTX is in the repository, so building needs only Rust.
- `gpu/card.rs`: the forward pass. The card does everything but the routed experts of short passes. Long passes (64 tokens on) do those on the card too.
- `gpu/cache.rs`: experts in memory. Records lie in `<model>.experts` (22.5 GB, made at the first start); `.hot` beside it notes the most used, to be
  loaded first. Both can be deleted at any time.
- `gpu/hot.rs`: experts on the card, in memory that is idle between long passes. Must not change a bit: check with `A16_HOT=0`.
- `gpu/eye.rs`: the vision tower, in the long passes' memory. `gpu/heat.rs`: rests when the processor nears `heat=`.
- 4 threads, `block` at most 2048, at least 5 GB free to start. The launcher asks for 9 GB with a card, 26 without. The engine ends with its launcher.
- Expected from `accuracy.sh`: KL 0.0886 and 0.0822, top-1 519 and 515 of 600, the same bits for 1, 3 and 4 a pass, one hash for all draft settings.

## Mistral 5 Nano (x86-64 Linux, with or without an NVIDIA card)

Tests: `a16 nano <gguf> tokens=<int32 file> [n= step=1..256 dump= from= gen= out= ram=GB card=layers pt=threads]`, on two laptops also `peer= next= draft=`. The server and chat take two
laptops (`scripts/nano.sh`, `a16 serve <gguf> peer=`, `a16 nano-help`), or the launcher (`nano=`, `peer=`, `nanoctx=`; below). Pictures with the `mmproj-` file beside the model (below). No JSON schemas.

- The file is ggml-org's MXFP4 GGUF (architecture `nemochonk`), used as it is: nothing is written beside it. 40 blocks over three residual streams, 32 with Gated DeltaProduct
  (three DeltaNet steps a token; only the first forgets, only the last is read), 8 with attention over the 2,048 best positions, 28 with 10 of 512 experts in a latent width of 768.
- `b32.rs`: products with the file's own blocks of 32 columns (MXFP4 and Q8_0); the vectors as int8 with a scale for every 32 columns. Each (row, vector) is summed by itself, so any
  number of tokens a pass gives the same bits, on the card too. The card and the processor do not give each other's bits.
- On the card (3.5 GB, fits a 4 GB one with 175 MB left): all but the routed experts, attention, the last product and the embeddings. The router and the experts' inputs come from the streams a
  layer starts with, so the processor does the experts while the card does the rest of the layer. Weights lie in one allocation: the driver rounds each up to 2 MB.
- `Far`: routed experts in memory, 3.34 MB each, read with O_DIRECT; the most used stay (a use counts half after 100 passes). In passes of 32 tokens on, the layer whose turn is furthest away makes room.
- `A16_EXACT=1` with `card=0`: vectors not rounded, the reference for accuracy.
- Expected against that, 160 tokens: KL 0.0027 with the card, 0.0025 without, llama.cpp 0.0034. Against llama.cpp: 0.0034 (311 of 320 the same best token), past position 2,048: 0.0024 (147 of 150).
- The Dell alone writes 10.8 tok/s with 26.6 of 47.9 GB of experts in memory: experts 37 ms, the last product 26, waiting for the card 13, attention 8, the SSD 6.

**On two laptops** (`src/gpu/pair.rs`; 2026-12-23): the Dell (first: server, tokens, sampling) and the P1 over Thunderbolt.

- Both keep the three streams and run every layer. Each card computes half of the heads and half of every feed-forward; the halves are swapped by TCP. Each routed expert is run by one side; the sums
  are added as i64 in steps of 2^-32, so it doesn't matter to a bit who runs what, how many tokens a pass has, or what is on the cards.
- `Link`: Thunderbolt's network driver holds small packets back, so a thread on each side sends 64 bytes every 15 us on a second connection: a question and answer take 45 us, not 700. MTU 1500.
  One lane of 20 Gb/s, 1.5 GB/s each way at once. A second cable is no help: with this chip's firmware the driver drops the first connection (`icm_tr_xdomain_connected`).
- `Dir`, the same on both sides, knows which side has which expert. It moves work to the less busy processor and the most used experts to the cards. `<gguf>.uses` notes how much each was used.
- `Hot`: experts on the cards (the same bits). In passes of 16 tokens on, each side also sends its most wanted ones to its card, as many as are done before its processor is. How long that takes is
  timed at the start: 0.53 ms each on the Dell (8 lanes), 0.42 on the P1 (16; probably held back by the copy in memory).
- **Never pin the experts' memory** (`Cu::pin` of 29 of the Dell's 31 GB): the system had nothing left, killed its journal, and answered nobody for about 20 minutes. They go through four small pinned buffers.
- Long readings (`Pair::long`, since 2026-12-25): up to 2,048 tokens whose logits nobody wants go through a layer together (`lot` says how many; fewer when the cards' memory is short). Router, heads and
  feed-forward take them 256 at a time, the experts all at once: so an expert that lies in the computer's memory is sent to the card once for 2,048 tokens, not up to eight times. Two threads (`LANES`, each with a
  queue of its own: `cuda::Lane`) copy and run them, while the processor does the least wanted ones. The streams and what else such a pass needs lie on the card between context and experts (`Spots`).
  The draft layer is fed after the last layer, 256 at a time. The bits are those of short passes. `A16_WIDE=` (a multiple of 256, the same on both computers): another size, for tests.
- Drafts: the draft layer from the mtp- file (layer 40; split like the others), or repeats of the text (`Look`); up to 3 a pass, fewer when unsure (`A16_UNSURE`, 0.4). Written text is the same without.
- Steps back: the last pass's tokens (`keep`), or to one of six kept states (`mark`, `rewind`; `pair::PLACES`): before the first user turn, before the last one, before what JoltDesk adds to the last
  message only (`chat::NOTE`), and before a prompt's last token. What comes after a changed place is read again, so a long reply after such a note is read once more.
- `heat::board` (ThinkPads; `board=75`, 0: off): rests a little between layers when the board's slow sensor (SEN2) passes 74 degrees, and logs all of them if the firmware's limit falls below 14 W.
- The attention's caches lie on the cards, a position's of all layers together (13.8 KB), from the start of what is free there; experts fill it from the end. `Dir::open` says how many places the chat's
  length leaves, and those beyond go before a pass needs them. So a large `ctx` costs nothing until it is used: 275 + 272 experts at the start with 64k, about one fewer on each card for every 240 tokens.
  Past position 12,288 (`Pair::near`, at most `CLOSE`), a position leaves only its index key on the card (4.6 KB; each token looks at all of them) and its keys and values lie in the
  computer's memory, in place of experts there (0.76 GB on each with 92k), as a token reads only 2,048 of these. Each card always keeps 32 experts. The engine says how much fits if a `ctx` does not; the setting
  takes up to 128k. What a pass wants of the later positions is first brought to the card, each once: the shelf (`nwant`, `nshelf`, `nbring`; 1 KB a place). In passes of few tokens each layer has 4,096 places
  that last from pass to pass (`wh`: where a position stands); in long ones all layers' places together serve one layer after the other (`nshelves`), and the layers' own are void after that (`Pair::void`).
  A position that is written anew leaves the shelf (`nkv`). What finds no place is read from the computer's memory directly. `A16_STATE=<file>` with `state=save` keeps what a long text left behind (0.9 GB on each
  computer, set it on both), and `state=load` with a longer text goes on from there: old and new builds can be compared at 60,000 tokens in a minute. Use the same `ctx=` for both. To test this with a short text: `A16_NEAR=500` (the split at that position) and `A16_STEP=34` (each position takes 34 times the memory on the card).
- Pictures (`src/gpu/nanoeye.rs`, kernels at the end of `nano.cu`): Pixtral's tower, on the first computer's card. `Pair::see` lends it the memory that the context and the experts share: what lies there waits in
  normal memory meanwhile (160 to 400 MB). The rows go to the second computer too; their tokens are `PIC + number * CELLS + row`, as in `model.rs`. The weights are the file's int8, but the inputs of its products
  stay f32: rounded to int8, as llama.cpp does on a processor, some rows come out quite different (cosine 0.3). Resizing is OpenCV's bicubic, not rounded. `most` cells a picture (1,024; the model takes 3,025).
  `a16 nano-see <mmproj> image= out=` runs it alone; `a16 nano ... peer= image= mmproj=` puts a picture under the tokens from 1 << 31 on. A picture of 431 tokens takes 4 to 6 s, one of 1,000 about 15.
- The launcher (`gate.rs`, `Conf::second`): a request that names `mistral-5-nano` goes to it, any other to the first model. The other one is unloaded once its requests are done. The second computer runs
  `a16 nano-help` as a service that restarts: it takes memory only when called, and refuses with less than 9 GB free. Silence for 20 s in a pass (300 while loading) ends either side; the helper also
  ends after two minutes without the first one's beat.
- `src/nanochat.rs`: the format of the file's template. "xhigh" is its max; "off" is ours: low, with an empty thought.
- `A16_USES=<file>`, `A16_KEEP=0` (don't write it), `A16_HOT=<most on a card>`, `A16_SWAPS`, `A16_MOST`, `A16_BEAT` (us): for tests.
- Expected: KL against llama.cpp 0.0031 (315 of 320), past position 2,048 0.0027 (145 of 150).
- Speeds: chat replies 25 to 35 tok/s (six short ones), a code text 34, a well-known novel 54 (nearly all drafts right). Reading: 4,400 tokens 276 tok/s when cool, 58,000 tokens 228, from 58,000 to 92,300 with both hot 187 (since 2026-12-25;
  FINDINGS); 600 tokens 195, 100 tokens about 100 (before that; up to 256 tokens nothing changed).

## The built-in Radeon (x86-64 Linux)

Part of the same build; used if `libvulkan.so.1` is there, no NVIDIA card is used, and an AMD chip inside the processor adds up packed int8 products in
hardware (Vulkan 1.3). `card=off` leaves it out. It only works on passes of 32 tokens and more: writing stays on the processor.

- It never changes a bit. Each product is split by rows (experts: by jobs), both sides form the same integer sums and round alike. `cargo test --release same_bits`
  on that machine compares them; run it after any change to `src/radeon` or to the x86 kernels it copies (`w8_seg`, `kq_seg`, `gate4`, `silu_mul`, `quant`, `quant2`).
- `radeon/vk.rs`: the driver's functions, memory, jobs, and the split, which it learns from how long both sides take. A job writes its number to memory when
  done; the thread that handed it over watches for that.
- `share.comp` (dense products; with `UP` the mixers' gates and mean), `expert.comp` (4, 5 and 6 bits, both halves), `act.comp` (between the halves), `exact.glsl`
  (rounding). `scripts/spv.sh` compiles them (needs `glslc`); the `.spv` files are in the repository, so building needs only Rust.
- **Memory must come from the driver** (`Vk::alloc`), not from the program: FINDINGS. It can't be swapped out, and past the kernel's limit
  (`/sys/module/ttm/parameters/pages_limit`, usually half of all memory, whatever `mem_info_gtt_total` says) the whole machine stands still. So the engine
  takes at most 0.8 of the limit (`most`): 13.1 GB on the server, which holds the dense part and the experts of about half the layers. The others'
  experts stay with the processor.
- When trying things there, run the engine under a guard that ends it when memory runs low.

## Development Commands

- Install: Rust and the Visual Studio C++ build tools for ARM64
- Build: `cargo build --release`; the reference: `cd tools/exact && cargo build --release`
- Build for the Linux laptops on Windows (they have no Rust): `rustup target add x86_64-unknown-linux-gnu`; copy from a laptop into one folder `Scrt1.o`, `crti.o`, `crtn.o`,
  `libc.so.6`, `libm.so.6`, `libmvec.so.1`, `ld-linux-x86-64.so.2`, `libgcc_s.so.1`, `libc_nonshared.a`, the empty `libpthread.a`, `libdl.a`, `librt.a`, `libutil.a`, and gcc's
  `crtbeginS.o`, `crtendS.o`; make `libgcc_s.so` (a copy), `libc.so` (`GROUP ( libc.so.6 libc_nonshared.a AS_NEEDED ( ld-linux-x86-64.so.2 ) )`) and `libm.so` likewise. The linker is
  the toolchain's `rust-lld` (`CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER`), with `RUSTFLAGS`: `-Ctarget-cpu=x86-64-v3 -Clinker-flavor=ld.lld -Cstrip=symbols`, and as link
  arguments `-L<folder>`, `-dynamic-linker /lib64/ld-linux-x86-64.so.2` and the five `.o` files. Use the older glibc of the two (the Dell's 2.43).
  Tests: `cargo test --no-run` the same way; the picture tests look for `tests/pictures` under the Windows path of the build, so make a link of that name to `.` there.
- Start: `.\start.cmd`, then http://127.0.0.1:8190
- Test: `cargo test --release`, `target/release/a16.exe pool`, `bash scripts/accuracy.sh`; with the server running
  `python scripts/api.py`, `python scripts/longchat.py` and `python scripts/pictures.py`
- The tower: `a16.exe see <mmproj> image=<file> out=<f32>`, then `python scripts/vision-check.py`
- Speed: `bash scripts/speed.sh`, `bash scripts/compare.sh`

Expected from `accuracy.sh`: KL about 0.096 (short) and 0.086 (long), the same bits for 1, 3 and 4 a pass, one hash for all
draft settings.

## Important Decisions

- **Judge accuracy against unrounded arithmetic, not another engine.** ToRc rounds too.
- **CPU only.** SME and NEON together were fast enough; the NPU was tried on branch `npu` (`src/npu.rs`, not in
  `main`): reading 4 to 7% faster, not worth its memory and the dependence on GenieX. See FINDINGS. The GPU was not tried with this
  engine; it shares the same memory, and llama.cpp on it reads slower (336 tokens a second) than this engine does on the CPU.
- **One weight layout for SME and NEON**, with exact integer sums, so any core can do any piece.
- **A second int8 plane only where it counts** (mixers' low rank, recurrent and attention outputs, experts' middle), and a
  scale for every 512 columns. More planes cost time; fewer cost accuracy.
- **Drafts with the model's own block**, their number chosen from probabilities and measured times.
- **The vision tower is f16, not int8.** It amplifies rounding: ToRc's 8-bit tower is 17% off the f32 result, this one 1 to 3%.
  The widening FMOPA does 2.3 T products a second, twice what f32 does, and NEON adds nothing to it.
- **The server is for this machine only**: it listens on 127.0.0.1 and checks Host and Origin, so web pages can't use it. Other
  machines come in through the launcher alone, with a key (the owner's wish for the Linux server, 2026-12-13).

## Known Issues and Pitfalls

Fixed, not to be repeated:
- *SME blocks must name p0 to p15 as clobbered*: smstart and smstop clear every predicate register, and the compiler keeps SVE masks
  in p2 to p15 in auto-vectorised loops. In the image engine, which copied these kernels, a loop after `tile` lost its mask and wrote
  zeros. Here only p0 and p1 were named until 2026-12-14; no function with an SME block used p2 to p15, so no result was ever wrong.
- *Long chats, small passes*: work was split by the last token's number of positions, but past 2,048 tokens an earlier token of
  the pass can have more. Its newest positions were skipped. Use the largest (`parts` in `model.rs`, `attn`).
- *Waiting for the SSD in the writing loop*: n-gram rows are now requested on a helper thread.
- *The draft block after a follow-up*: `write` must save the last token's streams (`tail`), or the next draft starts from old
  ones.

- *Calls sent only once whole*: a client saw nothing for minutes while a file was written, and one that left was not noticed.
  `chat::Live` turns the model's call format into JSON pieces as it comes; text values stream, others wait for their end.
- *JoltDesk's note* (`<bolt_permission_state>`) is in the last message only, so the next request differs there. `chat::prompt` keeps a
  state 4 tokens before it. A new thinking level changes the prompt's first line, so the chat is read again.
- *Servers left running unseen*: closing a window ends its programs, but killing its cmd (or an app that started it hidden and went
  away) does not. `follow=1` (`sys::follow_parent`) waits for the parent process and exits with it.
- *Progressive JPEGs with reduced colour came out garbled*: the decoder taken from ToRc walked single-component scans in
  interleaved order. `tests/pictures/prog.jpg` guards it.
- *A client that left was not noticed* when it had not asked for a stream: its whole prompt was read. `serve::gone` looks at the socket.
- *The tower's heads are 72 wide*, not 64 (1152 / 16). The numpy version (`scripts/vision-check.py`) showed it.

Approaches that failed:
- One int8 scale a vector, or only finer scales without second planes: too inaccurate (KL 0.15).
- Testing accuracy on famous text only: the model knows it by heart and it hides errors.
- Checking accuracy only below 2,048 tokens: that missed the bug above.
- Making references with `hp=64`: that switch does nothing in `tools/exact`. Exact is `hp=2` with `GOLD` unset.

Environment:
- Linker error 1104 means the path is too long.
- Measuring right after another engine ran gives low numbers: the n-gram table must come back from the SSD. Read the prompt once or
  twice first, and run engines in both orders.
- In standby everything stops; a test that "hangs" may just have slept. Check the power log.
- `panic = "abort"`: a panic anywhere ends the server.
- The exact reference is an early copy of the engine; changes to the model's maths have to be made in both.

## Conventions

- Comments say what a thing is or why, in short plain sentences. Short names inside kernels.
- `unsafe` is normal here; a slice from `P::sl` has one writer at a time.
- Parallel work is written with `th.each(items, ...)` inside the one running region, not with new threads.
- Numbers in the docs are measured, with the conditions given.
