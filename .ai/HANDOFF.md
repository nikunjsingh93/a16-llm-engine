# Development Handoff

## Last Updated

Date: 2026-12-25
Agent: Claude Code (Opus 5.6)

## Current State

The engine, server and chat page work, with pictures, a tested 128k context, and streamed tool calls for agents' apps. The three
engines have been compared in two short rounds.

The same engine also runs on an x86-64 Linux server, behind a launcher, and is in use there. Branch `wvx` was merged into `main` on
2026-12-14: one code base, and the build picks the processor's kernels. Since the same day the graphics chip in that server's processor helps
reading (branch `radeon`, merged).

The version for Linux laptops with a 4 GB NVIDIA card is in `main` too (merged 2026-12-14). On the owner's ThinkPad P1 it runs at boot as the user
service `a16`, in place of a llama.cpp launcher (`models-launcher`, disabled), with its settings in a file outside the repository. The Dell runs it the same way.
Their launchers also make, edit and enlarge pictures on request (FLUX.2 Klein, FLUX.3 Klein, Z-Image-Turbo, Real-ESRGAN), and songs (ACE-Step 1.5, since 2026-12-25 its larger XL Turbo on both, and the 2B model for longer songs).

Since 2026-12-23 both laptops together run Mistral 5 Nano (MXFP4, 92k of context, drafts, pictures). It is in the Dell's launcher beside Qwen4, on the same port; the ThinkPad's part is the
user service `a16-nano`. One model at a time: each laptop answers 503 for Qwen4 while Nano has its memory. Both need the same build of `a16`. The ThinkPad's own `a16` service (Qwen4)
and the Dell's run the launcher build with longer songs (2026-12-25); `a16-nano` has the build before it, with the same Nano.

## Recently Completed

- 2026-12-25: **longer songs with the smaller model, up to 10 minutes; the style is kept when the words are sent** (asked for). Changed: `src/song.rs` (`Conf::long`, `pick`, `longer`, `length`, `style`, `asked`),
  `gate.rs` (one line), `main.rs` (settings `acelong`, a folder, and `acefit`, seconds), `settings-nvidia.txt`, README, PROJECT. XL makes songs up to `acefit` (Dell 240, ThinkPad 225), the 2B model the longer ones and every
  "longer song". Installed as the launcher on both (before: `a16.before-longer`, `a16-settings.before-longer.txt`); the ThinkPad's `a16-nano` was left as it was (the same `HELLO`).
  Checked: 30 tests on Windows, the 12 of song and gate on the Dell. By real requests: own words 4:00 with XL on the Dell (style, 96 BPM and G major kept) and with the 2B model on the ThinkPad, "a longer song" 6:00 there,
  "make it longer" streamed on the Dell (6:00, 238 s in all), Nano on both, Qwen4 on both, a picture on the Dell. JoltDesk 0.20.0 needs no change: its own `fetchSong` took both songs of 6:00 (8.6 MB; it takes 30).
  Not checked: how the long songs sound; 10:00 was made with the programs alone, not through the launcher. The engine did not change, so `accuracy.sh` was not run.
- 2026-12-25: **songs with ACE-Step 1.5 XL Turbo (Q5_K_M) on both laptops** (the owner compared it with the 2B model and Q4_K_M, and chose it). No code changed: `acestep` in both settings files now names the folder
  `ACE-Step-1.5-XL` (the XL transformer, and links to the other three files in `ACE-Step-1.5`); before: `a16-settings.before-xl.txt`. Q4_K_M is kept in `ACE-Step-1.5-XL-4bit`. Both launchers restarted.
  Checked through the launchers: Dell 4:00 in 191 and 208 s, ThinkPad 3:30 in 207 s (the words before that not counted). Times and memory: PROJECT.md, "Songs through the launcher".
  Then a song of 4:00 did not fit on the ThinkPad with XL, and words sent in the message lost their style to the planner: both solved by the next change.
- 2026-12-25: **Nano reads long prompts about twice as fast** (asked for, after a look at strata-c2-lite). Up to 2,048 tokens go through a layer together, so each expert is sent to a card once for all of them; and new kernels
  for the experts and the dense product. Changed: `src/gpu/pair.rs` (`long`), `cuda.rs` (`Lane`), `nano.cu`, `nano.ptx`, `src/gpu/nano.rs`, `src/nano.rs`, `nanochat.rs`. How: PROJECT.md, "On two laptops"; times and what
  did not help: FINDINGS. The two computers' version changed (`HELLO`), so both need the same build. Installed on both (before: `a16.before-wide`).
  In turn with the old build: 4,400 tokens 276 against 139 tok/s, 4,196 after 58,000 227 against 121, 34,300 up to position 92,300 with both hot 187 against 86. Writing as before.
  Checked: the same bits (100 rows of logits and the written tokens) in all three, and at 4,400 with `A16_NEAR=3000`, `A16_WIDE=768` and 4096 (these with the kernels in place); Nano on the Dell alone the same bits as its
  reference; Qwen4 on the Dell the same logits and 150 tokens as before; 28 tests on Windows. Through the launcher: a chat of 11,940 tokens (260 tok/s), a second question (11,939 kept), a client that left while it read, a picture.
  Not run: `accuracy.sh` (Qwen4's forward pass and kernels did not change). Known: whether the client is still there is looked at between passes, so after it leaves it can take up to about 10 s until the next request starts.
- 2026-12-24: **songs on the ThinkPad too** (asked for). The Dell's models and programs copied over the cable (checksums right; the same card and kind of processor, so nothing was built), into `ACE-Step-1.5`
  beside the other models, the programs in its `engine`. The launcher is the Dell's file (before: `a16.before-songs`, `a16-settings.txt.before-songs`); songs are kept in `Music/a16`.
  Checked there by real requests: 0:30 without a singer in 53 s the first time and 35 s the second (Dell: 20), 1:30 sung in 59 s, 1 min 45 s with the writing, over the network; most of the card used 2,959 MiB (the 0:30 song).
  Qwen4 gives the same 145 tokens as with the build of 2026-12-22, at the same speed (20.9 and 20.4 tok/s); a picture at 512 in 21 s; Nano from the Dell. How the songs sound was not checked.
  **While Nano is loaded, a song or a picture asked of the ThinkPad fails**, since its launcher does not know of `a16-nano`. Nano goes on answering. Asked of the Dell it works, as that launcher unloads Nano.
  Since the same evening the reply says why ("the graphics card has too little free memory. Another model may be using it ..."; `full` and `run` in `paint.rs`), on both laptops (before: `a16.before-message`).
  Checked: 28 tests on Windows; with Nano loaded, a song and a picture on the ThinkPad give the message; then a song on the Dell unloaded Nano, and one on the ThinkPad worked.
- 2026-12-24: **songs through the launcher** (asked for: "add song requests for backend", in the same launcher). New: `src/song.rs`. Changed: `src/gate.rs` (`sing`, `written`, `Own`: the reply that pictures and songs share,
  `GET /audio/`), `paint.rs` (`run`, `Temp`, `random` are shared; pictures as before), `main.rs` and `settings-nvidia.txt` (`acestep`, `ace`, `acedevice`, `songs`), README, AGENTS, PROJECT ("Songs through the launcher": format,
  phrases, times). The engine writes the words, ACE-Step sings them. Installed on the Dell (before: `a16.before-songs`, `a16-settings.before-songs.txt`); songs are kept in `Music/a16` there.
  Checked: 28 tests on Windows, the 15 of `song`, `gate` and `paint` on the Dell. There, by real requests: an instrumental of 0:30, sung songs of 3:40 and (Hindi, over the network, not streamed) 2:10 in 1 min 42 s
  with the writing, one with its words given, "make it faster ... 1 minute" after a song, a client that left (nothing stayed behind), the MP3 over HTTP. After installing: a Qwen4 chat, a picture at 512, a Nano chat with both
  laptops (`HELLO` did not change, so the ThinkPad's build still fits).
  **Not checked: how the songs sound, and whether the words are sung as written.** No speech recogniser was at hand, and `ace-understand` is no judge (it heard Norwegian in an English song). `accuracy.sh` was not run: nothing of the engine changed.
  Known: after a song, a message that begins with "make", "add", "change" and the like counts as a change to it (pictures do the same). Next: JoltDesk's player (its text was given to the owner).
- 2026-12-24: **a song made on the Dell: a trial of ACE-Step 1.5, outside the engine** (asked for). No code of this project changed; launcher, settings and services as they were.
  On the Dell: acestep.cpp (MIT, commit dea01b4) in `~/build/acestep.cpp`, built with Vulkan (its compiler `glslc`, unpacked from Ubuntu's packages without installing, in `~/build/acestep-tools`);
  the models (MIT, 5.65 GB, checksums right) in `ACE-Step-1.5` beside the others: turbo Q8_0, song planner 1.7B Q8_0, text encoder, decoder. The test with its logs: `~/build/acestep-test` (`run.sh`).
  One run, 90 s of song with lyrics, `--device Vulkan1`, `--vae-chunk 512`: 16 s for `ace-lm`, 41 s for `ace-synth`, loading included. Most of the card used: 3,715 MiB by `ace-lm`, 2,099 by `ace-synth`
  (measured once a second), so Qwen4 or Nano must be unloaded first. Qwen4 answered afterwards (31 s with loading). Not tested: longer songs, the 4B planner, the XL models, the ThinkPad.
  (Songs through the launcher came the same day: above.)
- 2026-12-24: **Nano faster in long chats** (asked for: writing had fallen to 15 to 17 tok/s at 60,000 to 70,000 tokens). Changed: `src/gpu/nano.cu`, `nano.ptx`, `pair.rs`, `cuda.rs` (`set`), `src/nano.rs`
  (`ctx=`, `state=`). How: PROJECT.md, "On two laptops"; times: FINDINGS. The two computers' version changed, so both need the same build. Installed on both (before: `a16.before-longchat`).
  At 62,000 tokens with both laptops hot (16 and 15 W), three rounds in turn: reading 85 to 87 tok/s against 71 to 83 (71 to 72 once both were hot), writing 22.3, 21.0, 20.7 against 21.4, 20.1, 19.2.
  At 3,000 and 20,000 tokens no difference beyond the noise (1 to 2%). So writing gained only about 5 to 8%: there the processors set the pace, and they are held back by heat.
  Checked: the same bits as before (logits and written tokens) at 62,000 tokens, and at 4,600 with `A16_NEAR=500` (passes of 17 and 256) and `A16_NEAR=3000` (passes of 7); the same 600, 450, 400 and 350 written tokens;
  21 tests on Windows. Through the launcher: a chat of 14,530 tokens, a second question (14,529 kept), a picture. Not tested: chats past 63,000 tokens with this build, Qwen4 on the Dell with it
  (`cuda.rs` only got one function more; `accuracy.sh` was not run).
  **The Dell does get over the heat**: after about 50 minutes' rest it was at full speed again (66 to 71 ms a pass), so `thermald` need not be restarted, as thought below. But it lasts only about two minutes of hard work. A tower
  fan on its open bottom took off 1 or 2 degrees and gave no speed. The owner's own chats went up to 77,700 tokens.
- 2026-12-23, evening: **Nano read every chat anew** (the owner saw it). JoltDesk's note stands only in the newest message, and Nano's one kept state lay behind it. Now six states, as for Qwen4 (`src/nanochat.rs`,
  `src/gpu/pair.rs`; the two computers' version changed, so both need the same build). Checked: chats with such notes read 153 and 158 tokens instead of 1,670 and 1,804, with the same replies as read anew;
  `pair-long` the same bits, the same 250 drafted tokens; 21 tests on Windows. The log now says how much of a prompt was as before.
  **Why writing falls from about 30 to 23 tok/s, and once to 15**: heat. After about 90 s the first laptop's processor is at 100 degrees and `thermald` holds it to 16 to 18 W (1.2 to 1.4 GHz; its limit there is
  a real one). The ThinkPad's firmware goes to 15 W (2.1 GHz) at once and, when its board gets hotter, to 5 W (0.8 to 1.3 GHz; 87 instead of 175 tok/s reading). `thermald` does not run on the ThinkPad, unlike
  what is said below. Its reset timer needs all sensors under 68 degrees, which does not happen while Nano works. New: `heat::board`. In a test of 5,800 tokens read and 4,000 written it stayed at 15 W with SEN2
  at 74 at most, and the rest itself was hardly or not needed: that SEN2 is what the 5 W follow is a guess; the log will tell. Tried and dropped: threads that sleep 5 us at a time while they wait (22 against 23
  tok/s hot, two runs each). Installed on both laptops (before: `a16.before-cache`).
  **The owner's own chat with it, by the server's log** (JoltDesk, tool calls, 27,600 to 47,700 tokens in 17 minutes): the first request after loading read 27,602 tokens in 212 s (130 tok/s). After it nearly
  all was kept: usually 2 to 5 s before writing, 31 s at most in what was looked at (2,703 new tokens). Reading new parts went at 86 to 107 tok/s, writing mostly at 16 to 22, no slower at 47,000 than at 36,000.
  So positions past 40,158, whose keys and values lie in the computer's memory, work in use. The ThinkPad stayed at 15 W. Not looked at: whether the answers were right.
  The same chat went on to 64,782 tokens, with eight screenshots (8,179 tokens) in it: writing mostly 15 to 20 tok/s, reading new parts 87 down to 68. Still open: 65,000 to 92,000 tokens. A new picture takes about 16 s, once;
  the log counts that as reading, so a request with one shows about 40 tok/s.
  **Still slow after a rest**: a new chat after 12 minutes without requests began at 100 tok/s reading and 17 writing (141 ms a pass; 60 to 70 cool). The Dell's processor was at 77 degrees, far under its 99, and still held to
  16 W. Not known: whether `thermald` goes by another sensor (STG1 stood at 80) or did not raise the limit again. To try, by the owner (sudo): restart `thermald` while nothing runs and read the limit. No page faults and hardly
  any waiting for the disk then, so memory was not it.
- 2026-12-23, last: **Nano with 92k of context** (asked for, together with pictures for it). Changed: `src/gpu/nano.cu` and
  `pair.rs` (later positions' keys and values in the computer's memory), `src/main.rs` (`nanoctx` up to 128k). How: PROJECT.md, "On two laptops". Installed on both laptops, `nanoctx = 92k` on the Dell (program
  before: `a16.before-92k`). Checked: the same bits past position 2,048 with `A16_NEAR=500` and with `A16_STEP=34`, the same 250 drafted tokens with `A16_NEAR=60`; loads with 92k, short chats as with 64k (27 and
  28 to 29 tok/s); Qwen4's reply on the Dell's port the same as before; 21 unit tests. Used by the owner up to 64,800 tokens (above); not yet beyond.
- 2026-12-23, last: **Nano reads pictures** (asked for; the owner agreed to the 1.83 GB `mmproj-` download, checksum right). New: `src/gpu/nanoeye.rs`; changed: `nano.cu`, `pair.rs`, `nanochat.rs`, `serve.rs`
  (`About::size`), `image.rs` (`cubic`), `main.rs`. How: PROJECT.md. Installed on both laptops (program before: `a16.before-nano-pictures`). Checked against llama.cpp with the vision file expanded to f32: rows' cosine
  0.99999 on average (least 0.9997) without resizing, 0.9998 (0.964) with it; the logits of the text after a picture: KL 0.017, where llama.cpp's own int8 tower gives 0.048. Through the launcher: a headline read, a second
  picture in the same chat (the first not read again), a text chat after it, Qwen4 with a picture. Text only: the same bits (`pair-long`), the same 250 drafted tokens; 21 tests on Windows, 23 on the Dell.
  Where reading goes, measured (2,240 tokens, one run of each build: 175 and 187 tok/s, so 5.3 to 5.7 ms a token on each laptop): the processors' experts take 3.0 ms on the first laptop and 2.7 on the second. The
  largest entry, "choose" (1.6 to 2.3 ms), is not choosing (that is 0.3) but giving the card its experts while the processors work. Then the wait for the feed-forward (1.25 and 0.76). The first
  laptop's hottest sensor reached 100 degrees within the run, its card fell from 1,485 to 1,215 MHz.
  Not tested: pictures in tool results, a picture deep in a long chat, more than two pictures. Seen on the way, not changed: `vis_v` in `kernels.cu` (Qwen4's tower on the card)
  sums over eight patches at a time without a check on the last ones. The patches are four a cell, so with an odd number of cells it adds four places past the end. Read in the code; its effect is not measured.
  A fix (`c < cols`) changes Qwen4's results for those pictures.
- 2026-12-23, later: **Nano in the Dell's launcher, and its context up to 64k** (asked for: both models on one port, 32k or 64k without a long test). Branch `nano`, pushed. How: PROJECT.md, "On two laptops".
  Changed: `src/gate.rs` (two models), `src/serve.rs` (`entry`, `NANO`), `src/main.rs` (settings `nano`, `peer`, `nanoctx`), `src/gpu/pair.rs` and `nano.cu` (the caches grow, experts give way), `settings-nvidia.txt`.
  Installed on the Dell (program and settings before: `.before-nano`). New on the P1: the user service `a16-nano` with its program in `~/a16-nano`; its launcher and Qwen4 are as they were.
  Checked: the same bits past position 2,048, and with `A16_STEP=24`; the same 250 drafted tokens; a short chat the same before and after a 4,038-token one; through the launcher both models listed, swapped, one asked
  while the other writes, no model named; one picture (Klein); on the Dell's own port Qwen4's reply the same as before. Each laptop refuses with a clear message when the other model has its memory.
  `cargo test --release`: 21 pass on Windows (one new). `accuracy.sh` not run again: Qwen4's forward pass did not change since. Loading takes 18 to 25 s. Not tested: a chat really filled past 6,600 tokens,
  the Dell's address from outside.

- 2026-12-23, morning: **Mistral 5 Nano over both NVIDIA laptops, with drafts, a server and chat** (asked for: steps 2 and 4 of the plan, and faster reading). Branch `nano`. How it works, speeds and
  what to expect: PROJECT.md, "Mistral 5 Nano", "On two laptops". New: `src/gpu/pair.rs`, `src/nanochat.rs`, `scripts/nano.sh`. Changed: `src/nano.rs`, `src/gpu/nano.rs`, `nano.cu`, `nano.ptx`,
  `src/tok.rs` (Mistral's words), `src/chat.rs` (`again`, moved from `glimchat.rs`), `src/pool.rs`, `src/linux.rs`, `src/main.rs`. The mtp- file (3.5 GB, checksum right) is on both laptops.
  A mistake to remember: pinning 29 GB of the Dell's memory locked it up for about 20 minutes (its journal was killed; the owner's service lived on). Test under a guard that ends the program below 1 GB free.
  Heat sets the speed: the processors' long-term limit falls to 15 or 16 W on both (by `thermald` on the Dell, by the firmware on the ThinkPad; `/sys/class/powercap/intel-rapl-mmio:0`), on top of the owner's cap of 60% of the clock. The Dell's then ran at
  1.2 GHz while reading. After a 6,512-token prompt (111 tok/s) it wrote 15 tok/s. Fewer threads (4+4, 5+4) or a slower beat (40 us) were no better.
  Checked: the same bits for 7, 17 and 256 tokens a pass, and without experts on the cards; the same 250 tokens with and without drafts; KL as in PROJECT.md; one laptop alone as before, to the bit. The tokenizer
  against llama.cpp's on 237,281 tokens of code and mixed scripts: the same. By the API: two turns, two calls at once and their results, a stop string, a client that leaves, the same question twice.
  Qwen4 against the installed build: the same 600-token dump, 300 written tokens (drafts 3 and 0) and tokenizer; `accuracy.sh` on the Dell gives the expected numbers. `cargo test --release`: 20 pass on Windows, 21 on
  the Dell. `glimchat.rs` was only compiled, not run. The chat page loads with Nano (through an ssh tunnel), but chats were tried by the API only.
  Not done: the P1 as the first computer, contexts filled past 6,600 tokens. (Installed later that day, above.)

- 2026-12-23, night: **Mistral 5 Nano runs in this engine on the Dell alone** (asked for: step 1 of the plan under Next Steps). Branch `nano`. How it works, accuracy and
  times: PROJECT.md, "Mistral 5 Nano". New: `src/nano.rs`, `src/b32.rs`, `src/gpu/nano.rs`, `nano.cu`, `nano.ptx`. Changed: `src/main.rs` (command `nano`), `src/gguf.rs` (the size of type 39),
  `src/gpu/cuda.rs` (`Cu::open` takes the kernels), `scripts/ptx.sh` (both files; the script itself was not run, its command was, on the P1), AGENTS, PROJECT.
  The MXFP4 file is on the Dell beside the other models (53.4 GB, checksum right). Not installed; the services are as they were.
  Checked against llama.cpp (commit b580dc1, processor) on `tests/text`: 320 tokens, and 150 past position 2,048. Its times there: 58.5 s for 320 tokens, 274.5 s for 2,240;
  this engine 18.4 s and 71 s (from cold, card used, so not the same conditions).
  The same bits: 1, 3, 4, 7, 12 and 256 tokens a pass with the card (60 tokens), 7 and 256 past position 2,048, 1, 3 and 256 without the card (40 tokens).
  Qwen4 on the Dell, the installed build against this one: the same bytes for the 600-token dump, the same first 300 tokens written, with drafts 3 and 0. `accuracy.sh` itself was not run, nor
  `a16 draw` (no shared kernel was changed). `cargo test --release`: 20 pass on Windows, 21 on the Dell.
  A mistake to remember: `indexer.proj` is 4 rows of 3,072; read the other way, all is well up to position 2,048 and KL is 0.1 after it. Always check past 2,048 too.
  On the Dell for the next steps: `~/build/nano` (reference logits, `steps.sh`), `~/build/refdump`, `reftok`, `cmp`, llama.cpp in `~/build/llama-nano`.
  Not done: the server and launcher, its tokenizer, chat format, drafts, taking back tokens (its state can't yet), the P1.

- 2026-12-23: **one model over both NVIDIA laptops? Research only**, no code changed, nothing installed (asked for: a cluster over Thunderbolt with a bigger model than Qwen4).
  Candidate: Mistral 5 Nano Preview (GGUF architecture `nemochonk`, 95.2B, 6.7B active; ggml-org's MXFP4 file, 53.4 GB). From its header: 40 blocks (32 Gated DeltaProduct, 8 sparse
  attention with the 2,048 best), width 3072, three residual streams, 28 blocks with 512 experts of 3.34 MB in a latent width of 768, 10 used and one shared, 4 dense ones. Routed experts 47.9 GB,
  the rest 5.4 GB (4.6 read each token), so the dense part needs both cards. By calculation a token reads 936 MB of experts.
  Measured: the link is one lane of 20 Gb/s (JHL7540 in both), 15.3 to 15.7 Gbit/s by TCP. Round trip of 64 B to 8 KB by TCP: median 1,048 us, of 64 KB 175 us; both sides sending
  at once, 64 B to 24 KB: 128 us, which looks like the driver's interrupt timer (not proven). Memory with 4 threads: Dell 37 GB/s, P1 35. SSD: Dell 2.3 GB/s, P1 3.3.
  Splitting every layer takes about 72 exchanges a pass, so 9 to 38 ms with today's network driver, about 1 ms at the 7 to 14 us that BoltLink's author measured on this chip.
  Calculated, not measured: about 23 tok/s without drafts split that way, about 14 with whole layers on each side.
  Ways to a direct link: the kernel's own USB4STREAM (`thunderbolt_stream`, Linux 7.2 on: the P1 has it, the Dell's 7.0 does not), or BoltLink (outside the kernel, a day old, not reviewed;
  the P1 has Secure Boot on, so it would have to be signed). Next, only if the owner says so: the plan under Next Steps.

- 2026-12-22: **FLUX.3 Klein, "2k" and upscaling through the launcher** (asked for). `src/paint.rs` (`Kind::Flux3`, `pick`, `Up`, `enlarge`), `src/main.rs` (settings `flux3`,
  `upscaler`), `settings-nvidia.txt`, README, AGENTS; times and how it works: PROJECT.md. No kernel or forward pass changed; `accuracy.sh` was not run. `cargo test --release`
  20 pass on Windows and on both laptops. Installed on both (before: `.before-flux3`). Checked through the server on both: FLUX.3 pictures and edits, FLUX.2 Klein, enlarging, Qwen4's
  greedy reply the same bytes as before; FLUX.3 at 1536 on the Dell. Not tested: 8k, an attached photo through the upscaler, JoltDesk, the reverse proxy.

- 2026-12-21: **pictures through the launcher** (asked for: FLUX.2 Klein and Z-Image-Turbo from the laptops' Qwen4 API). New `src/paint.rs`; changed `src/gate.rs`,
  `src/main.rs` (settings `klein`, `zimage`, `sd`, `sddevice`, `pictures`), `src/image.rs` (`png`), `settings-nvidia.txt`, README; how it works and times: PROJECT.md.
  No kernel or forward pass changed; `accuracy.sh` was not run. `cargo test --release` 19 pass on Windows and on both NVIDIA laptops.
  Installed on both (the program and settings before are beside them as `.before-pictures`), with the image models in a folder each beside the Qwen4 model's.
  Checked there through the server: Qwen4's greedy reply the same bytes before and after, unloaded for a picture and loaded again; pictures of both models; edits of the last
  picture and of an attached one; the steps with the time left. First Qwen4 reply after a picture: 27 to 48 s on the Dell, 42 to 115 s on the P1 (16 GB).
  Built on the Zenbook for Linux: Rust's `x86_64-unknown-linux-gnu` library, `rust-lld` and the Dell's own glibc files (`-Ctarget-cpu=x86-64-v3`); no compiler is on the laptops.
  Not tested: through the owner's reverse proxy (the link uses its `Host` and `X-Forwarded-Proto`), JoltDesk (its side is done in its own repository), the Ryzen server with this build.
  Known: pictures are never deleted; a coding chat's "make it ..." right after a picture is taken for an edit.

- 2026-12-20, evening: **Muse Glimmer in Bolt (JoltDesk) was slow** (asked to check). From Bolt's own timings: thinking set to xhigh (4k to 7k tokens
  of thinking a turn), and each turn read again everything from about 150 tokens before the last prompt's end, the reply just written included (37 s, then
  140 s for 12.6k tokens). Two causes, both fixed in `src/glimchat.rs`: the model writes a tool as `bash.bash` (each tool is its own namespace) and the
  history said `bash`; and the model does not always cut text as the tokenizer would, so a returned reply came out as other tokens. Now earlier calls are
  written as the model writes them, and where a new prompt has the same text as the tokens read already, those are used (`again`). Bolt-like turns with
  tool calls now keep all but the last token (before: 45 of 158 written tokens kept). Also the guess tree counts attention, which grows with the context
  (`LOOK` in `glimrun.rs`): 35.3 to 36.1 tok/s at 20k, the same text. Greedy text the same with guesses 0 and 31 (story, edit), `cargo test` 14 pass.
  Installed in the model folder and started again. Not seen: Bolt's own requests (it does not save them), so check its `cache_n`.
  Learned: at 20k tokens attention is 56 of 200 ms in a pass of 16 (9 ms at 1k), and it computes at about 1.6 TFLOPS, so sharing reads between guesses
  would gain little. Thinking at low or medium in Bolt saves the most.

- 2026-12-20: **Muse Glimmer 1.5 30B runs in this engine on the Zenbook** (asked for), with its DFlash-2 drafter, chat format, tool calls and pictures. Merged into main.
  New files: `src/glimmer.rs`, `q4.rs`, `bfatt.rs`, `dflash.rs`, `glimrun.rs`, `glimchat.rs`, `glimeye.rs`. Changed: `src/serve.rs` (`About`, `listen`), `src/chat.rs` (`Tags`:
  how a format writes calls), `src/tok.rs` (its word pattern), `src/gguf.rs` (the size of type 3), `src/main.rs` (commands, the setting `guesses`), AGENTS, README, PROJECT, FINDINGS.
  How it works: PROJECT.md, "Muse Glimmer".
  Against llama.cpp b13527 (processor, 12 threads, DFlash-2 at 4 a pass), in turn, two rounds of seven prompts of 400 tokens, thinking low, on AC: writing 26 against 11 tok/s
  over all (2.1 to 3.2 times by prompt), reading 2.6k tokens 171 against 45. Shorter runs from cold are faster (30 to 55, repeating code up to 80). A picture of 1,000 tokens: 6.5 s.
  Checked: exact products against llama.cpp 508 of 511 the same best token; 1, 7 and 32 tokens a pass the same bits; the same greedy text with guesses 0 and 31 (two prompts of
  250 tokens); tokenizer the same as llama-tokenize on a book and odd text; tool calls, two in one message; a 22k-token prompt with two hidden notes; hanging up; the start script.
  The others unchanged: `accuracy.sh` as recorded (0.0956 / 0.0859, one hash 917c85371773f41e); Qwen4's server gives the same bytes as the last commit's for
  text, a tool call, a picture, a stream and the page; `a16 draw` the same bytes for both image models (random inputs, 2 steps); `cargo test --release` 14 pass.
  Installed beside the model (`a16.exe`, `settings.txt` with port 8191, `Start A16 Muse-Glimmer-1.5.bat`). The Qwen4 folder and the Image Studio keep their builds.
  Not tested: chats beyond 23k tokens, hours of use, many pictures.
  Checked on the Ryzen server (2026-12-20, main at 0d20452, built in a folder of its own, the service left running): builds, 14 tests pass, `accuracy.sh` as recorded
  (KL 0.0894 / 0.0888, the same bits, one hash b9a9d877f2ee39f4), and Qwen4's server gives the same bytes as 58207c8's for text, a tool call, a picture and a stream,
  at the same speed. The NVIDIA laptops were not checked. Glimmer itself is for ARM only. `a16 gate` would report Qwen4's name for it. Writing slows by about a fifth once the laptop is hot.
  Next: attention of long prompts (22k tokens read at 147 tok/s).

- 2026-12-19, later: **Muse Glimmer 1.5 30B tried on the Zenbook** with llama.cpp b13171 on the processor (asked for; no engine code changed, a16 does not run it).
  Meta's own Q4_K file, thinking low, on AC, one short run each: reading 49 tok/s at 2.8k tokens, writing 7.5 to 8.4 without drafts, 9 to 14 with its DFlash-2 drafter at 4 a pass
  (8 and 15 a pass were no faster). It is dense, so every token reads all 15.7 GB. This engine with Qwen4, same prompts: reading 538, writing 50 to 58. Both answered all four prompts
  rightly (Qwen4 first wrote a wrong assert, then corrected it). Pictures need a llama.cpp from 18 December or later (its PR 35153); not tested. Nor was the GPU.

- 2026-12-19: **experts on the SSD without an NVIDIA card** (asked for: the server runs other programs, and the model left them 2 to 3 GB). `ram = 17` in the
  settings; default 0, as before. Branch `ssd`. Files: `src/gpu/cache.rs` (`want_long`, `take`, optional card, layers left out),
  `src/model.rs` (`fetch`, `far`), `src/load.rs` (`far_or`), `src/radeon/vk.rs` (`fits`, `aside`), `src/run.rs`, `src/gate.rs` (`spared`), `src/main.rs` (`room`,
  `some_far`), `src/gpu/card.rs` (one call), `settings-linux.txt`, README, FINDINGS, PROJECT.
  Checked on the server: `cargo test --release` 14 pass; `accuracy.sh` with `ram=17` and `ram=0`: KL 0.0894 / 0.0888, top-1 520 / 518, the same bits for 1, 3 and 4 a
  pass, one hash for all drafts, and the dumps of both the same bytes. Through the server: 38,170 tokens at 141 a second, two hidden facts found, a picture right, at
  least 7.9 GB free (2.2 before). Old build against new: the Zenbook and the ThinkPad P1 give the same bits (p4k hash, 300 tokens, p600 dump) at the
  same speed; `accuracy.sh` itself was not run on those two. `a16 draw` was not run (the shared kernels did not change).
  Installed on the server with `ram = 17`, `block = 1024`; the program before is beside it as `a16.before-ssd`, the settings as `.before-ssd`. The P1 and the Dell keep
  their builds. Not tested: hours of use.
  Known, not changed: `card.rs` `far` sorts jobs by a key that SSD threads change meanwhile (`sort_by_key`); Rust may panic on that. `fetch` uses
  `sort_by_cached_key`; the same one-word change would do there. Next: that, and trying `want_long` in the NVIDIA version's `sort`.

- 2026-12-18: **`page = off`** for the launcher (asked for: the owner reaches all three Linux machines from the internet through a reverse proxy,
  and `/` showed the chat page to anyone). With it, `/` and `/index.html` answer 404 for everyone; `/health`, the API and its keys are as before.
  Default on, so nothing else changes. Files: `src/gate.rs` (`Conf::page`, the route, the test `no_page`), `src/main.rs` (the setting, kept from
  the engine's command line), `settings-linux.txt`, `settings-nvidia.txt` (described, commented out).
  Built on the server from `5ce9437` plus this change with `-Ctarget-cpu=x86-64-v3`, stripped; `cargo test --release -- gate:: settings`
  there: 3 pass (the whole suite was not run; no kernel or forward-pass code changed). Installed as the launcher's `a16` on the server, the P1 and
  the Dell (the one before kept beside it as `a16.before-page`), `page = off` added to each machine's own settings file, services restarted while
  no model was loaded. Checked from the Windows PC on all three: `/` 404, `/health` 200, `/v1/models` 401 without the key, 200 with it. Not
  checked: through the owner's proxy, a chat (the model was not loaded), the Windows build. The Linux zip of v0.1.0 does not have it.

- 2026-12-18: **the second NVIDIA laptop (Dell, Quadro T2000 4 GB, 32 GB) is open to the network**, like the P1. It already ran the v0.1.0 Linux zip's
  build as the user service `a16` (lingering) on port 8190, 96k context, from a zip folder under `~/Documents`. Changed there only: a settings file of its own,
  `~/a16-settings.txt` (the zip's NVIDIA settings with `host = 0.0.0.0` and `key = ~/a16-key`, the key file 600), named by `A16_SETTINGS` in the unit. No code
  changed. Checked from the Windows PC: `/health` 200, no key and a wrong key 401, the right key: `/v1/models` and a short chat (model loaded on request,
  answer in 12 s). `accuracy.sh` and speed there: the next entry. Its context was later set to 128k (not filled). Its desktop launcher (`a16-launch.sh`) only follows the service's log.

- 2026-12-18: **the second NVIDIA laptop** (Dell Precision 5550: i9-10885H, Quadro T2000 Max-Q 4 GB, 32 GB, Ubuntu 26.04, glibc 2.43),
  with the v0.1.0 Linux zip unchanged and NVIDIA's `nvidia-driver-595-open` (nouveau before it). Model copied from the P1 (sha256 the same),
  no `.experts`: the first start wrote it, loaded in 58 s, all 22.5 GB of experts in memory. `accuracy.sh` (references copied from the P1):
  KL 0.0886 / 0.0822, top-1 519 / 515, the same bits, one hash `ff508a103fb5cf10` for drafts 0, 1, 3, 21–24 tok/s, the same as the P1.
  Through the server with `settings-nvidia.txt` as it is: only 7–12 tok/s writing, because the processor sits at 87–92 °C and `heat = 94`
  makes the engine rest. With `heat=0`: 27–30 tok/s writing, 216 tok/s reading a 5.4k prompt (P1: 320–355). Nothing changed in the code.

- 2026-12-17: **does drawing a chat reply slow the engine?** A test for a possible front-end paper; no engine code changed. The test and its data are in a project of their own, `streaming-ui-paper` beside this repository: an
  Electron window with JoltDesk's own drawing functions (its `ab29f5d`), fed by `a16 serve` (build of 2026-12-16, port 8191, ctx=32k, drafts=3). 81 runs of 800 tokens, 9 rounds in
  rotated order, on AC, the same text every run. Writing: 62 to 63 tok/s with nothing drawn; plain text -1.7 %; only the unfinished part redrawn -1.5 %; everything
  redrawn (JoltDesk today) -3.0 % at 8k tokens on screen, -2.8 % at 16k. Two equal conditions differed by 0.4 %. A redraw takes 15 ms at 8k and 25 ms at 16k, against 1.4 ms
  for the unfinished part at 8k. With the engine idle: no clear difference at 8k, 10 % faster at 16k. Not measured: reading, battery, other chat apps. The moved test was not run again.

- 2026-12-16, evening: research for a paper on arXiv, no code changed and nothing run: [docs/PAPER-PLAN.md](../docs/PAPER-PLAN.md) (not committed). Others ran this model on
  this chip first (6 and 7 December), so the claim is speed and method, not being first. Found on the way: AtomicChat's file of the original weights (AD-Q4_K_M) has the
  output layer and 17 of the draft block's tensors in Q4_K, which `gguf::row` can't read; all results so far are with the uncensored variant. ToRc's "0 of 0 drafts" in
  `results` only means that it does not report the count. Next, if the owner wants the paper: Q4_K in `gguf::row` and `tools/exact`, then the plan's experiments 1 to 3.

- 2026-12-16, later: **Z-Image-Turbo's image transformer** in a16 (asked for), 4 times as fast as `sd-cli` on the GPU: 7.5 s a step at 1024
  against 31. Ideogram's code was split: `dit.rs` (shared blocks), `ideogram.rs`, `zimage.rs`, `draw.rs` (the command `a16 draw`; `a16 ideogram`
  still works), `lora.rs` (any number of LoRA files, with strengths). Attention goes through the keys by parts: 2K steps 20 % faster. Checked:
  Ideogram's bits as before at 512 (plain, add-on, two planes, `ref=`, 2 steps each); at 1024 the bits differ now, its accuracy
  does not (PROJECT.md); Z-Image against sd-cli; `cargo test --release` (8); the x86-64 build compiles. `accuracy.sh` as
  recorded (KL 0.0956 / 0.0859, the same bits, one hash). The Windows zip of release v0.1.0 was replaced with this build (from `c551458`; the tag
  still points at the older source); unzipped, its server answered at 45 tok/s. The Linux zip is the older build, which lacks nothing there.

- 2026-12-16: Ideogram run at 2048 x 1536 for the first time, no code changed: 57 s a step (attention 33 of it), 8 steps in 7 min 35 s, the
  picture right and its lettering too; with the add-on 2 steps in about 112 s, a sign misspelt. Decoding: `sd-cli` in tiles of 1024 px, 111 s.
  Local Image Studio now uses a16 at every size. Idea: attention took 12.7 times as long as at 1024 for 3 times the tokens (9 would be
  their square), so working through the keys in blocks that fit a cache may help.

- 2026-12-15: release v0.1.0 with two zips. `a16-windows-arm64.zip` (the X2 build, `start.cmd`, `settings.txt`); tested unzipped
  with the model here. `a16-linux-x64.zip`, built on the server from main with `-Ctarget-cpu=x86-64-v3` (no AVX-512 in it; needs
  glibc 2.39), stripped, with `start.sh`, both Linux settings files and `scripts/common.sh`. Checked with each machine's service
  stopped and started again: the server ran `accuracy.sh` with the recorded figures (KL 0.0894 / 0.0888, the same bits, one hash,
  19.1 tok/s), the ThinkPad wrote 22.3 tok/s and reused its `.experts` file. The start scripts now use an `a16` beside them when
  there is no `target/release` build. Both services now run the zip's `a16` (put at `target/release/a16`, the old one kept beside
  it as `a16.prev`; the rest of each folder is the older copy). The ThinkPad's `accuracy.sh` with it first: KL 0.0886 / 0.0822,
  top-1 519 / 515, the same bits, one hash for drafts 0, 1 and 3 (as recorded); its `target/check` now has the reference files.
  To make the next Linux zip: clone main on the server into a new folder, build with that flag, `strip`, zip the same files.

- 2026-12-15, evening: Local Image Studio (its own repository) now ships `a16.exe` inside its app and release; the Ideogram model
  folder on the owner's laptop no longer has `engine/`. Nothing changed in a16.

- 2026-12-15: Local Image Studio (its own repository) became a desktop app in its own folder and keeps a16 loaded through
  `a16 ideogram serve`; nothing changed in a16 for it. If serve's output lines change, change the studio too (see PROJECT.md).

- NEON's strips of weights put in SMMLA's order once per strip (`zip_panel`, `neon_16x16z`; image products 4 to 5 % faster, no
  extra memory), and `a16 ideogram serve` (the model stays loaded; jobs on the input). Checked: the same bytes as before (1 step at
  1024; serve's two jobs against run's); `cargo test --release` (8); `accuracy.sh` as recorded (KL 0.0956 and 0.0859, the same bits,
  one hash). Its writing speed was lower in that run (28 to 39 tokens a second against 35 to 46 that morning) after an hour of
  benchmarks; that path did not change, so heat is likely, but not checked. Local Image Studio uses serve, ending it after 2 idle
  minutes: Fast at 1024 in 40 to 42 s, 8 steps at 1024 in 107 s (hot laptop), the same pixels as before.

- Faster image products, same bits: `sme_32x32_raw` in `src/arm/kern.rs`, used by `mul_strips` only (details in `.ai/PROJECT.md`).
  Checked: the same bytes as before for 1 step at 1024, the add-on's 2 steps at 1024, and an 8-step edit at 512; `accuracy.sh`: KL
  0.0956 and 0.0859, top-1 522 and 530, the same bits for 1, 3 and 4 a pass, one hash for all draft settings (as recorded).
  In Local Image Studio (its own repository): an 8-step 1024 picture took 111 s, 100 s with a prompt read before (it keeps read
  prompts; the same pixels), against about 170 s before decoding and these changes; sd-cli now runs with `-t 18` (prompt reading
  12.6 s to 7.8 s, the same result; Z-Image's picture the same).

- Local Image Studio has its own public repository, `nikunjsingh93/local-image-studio` (code, launcher and its source, a README;
  no models or engines). See `.ai/PROJECT.md`. Its working copy is the studio's folder itself, so commit and push there after changing it.

- Ideogram editing: `a16 ideogram run ... ref=<npy>` takes a photo's latent (`Model::reference` in `src/ideogram.rs`; details and
  checks in `.ai/PROJECT.md`). Checked: one step at 512 agrees with sd-cli at cosine 0.9994; without `ref=` the same bytes as before
  (1 step at 1024); `cargo test --release` (8) pass. Kernels unchanged, so `accuracy.sh` was not rerun. Decoding at 1024 went from 72 s
  to 19 s with `conv_direct_mode = "on"` (also in `scripts/ideogram-draw.py`). Image Studio (its own repository) now has an Edit
  mode: a photo, a brush mask (the new picture inside it, the photo itself outside, blended over 16 px) or none (the whole photo by the
  prompt); it adds "Keep everything else the same." when the prompt says nothing of keeping. Measured there: a brush edit at 512 x 384
  in 36 s, at 1024 x 768 in 1 min 55 s; outside the mask the pixels are the photo's exactly. Lesson: name the thing to change ("the white
  bus on the right"); "the bus" was copied unchanged at 1024. The studio also stops its server about 10 s after its last tab closes, and
  a second copy can no longer bind the same port on Windows.

- Ideogram 4.6 dev's image transformer is a command of a16 now (`a16 ideogram run`, `src/ideogram.rs`, `src/npy.rs`, `scripts/ideogram-*.py`),
  moved in from a separate project so that both use the same kernels, threads and GGUF reader. Shared code changed: `mul1` takes the
  columns `part` segments at a time (`mul` passes all of them, `mul_strips` one for NEON), its NEON buffer is 12288 columns wide, the SME
  kernels take the scales' stride apart from the segments' count, `vision::arch` is public, and `softmax` zeroes the empty pair after an
  odd token count. Checked: `a16 ideogram` gives the same bits as the separate program (3 steps, and 2 with the add-on); a16's tower
  (color.jpg, gray.jpg) and the 600 rows of `p600` logits are the same bits as before; `cargo test --release` (8) and `a16 pool` pass;
  `accuracy.sh`: KL 0.0956 and 0.0859, top-1 522 and 530, the same bits for 1, 3 and 4 a pass, one hash for all draft settings (as recorded).
  Image Studio (its own repository) calls `a16.exe ideogram` (at first up to 1024 px, at every size since 2026-12-16), with a Fast option (the add-on, 2 steps) and
  8 steps by default; the owner wants a picture within about 3 minutes. Measured there at 1024: Fast 1 min 41 s, 12 steps 3 min 34 s
  (8 steps estimated at 2.7 min, not run). At 1024: one step agrees with sd-cli at cosine 0.9997. Not run: 2048.
  Next: why the products reach 4.8 TMAC/s here against a16's 7.2 (decoding is solved, see above).

- Every SME block (`sme!` in `src/arm/kern.rs` and `tools/exact`, `tile` in `src/arm/vision.rs`, `tools/probe`) now names p2 to p15 as
  clobbered too: smstart and smstop clear them. Found in the image engine, where a loop after `tile` wrote zeros. Here it was latent only:
  in the build before the fix, none of the functions holding an SME block (`main`, `vision::attend`, `vision::product`, `kern::arch::mul1`,
  exact's `kern::mul`) used p2 to p15 (checked in the emitted assembly). After the fix, on the Zenbook: the tower's rows (70 and 1024
  tokens) and the 600 rows of logits of `p600` are the same bits as before, KL 0.096; the same 300 tokens written; reading about 630 and
  writing 48 tokens a second in both builds, the tower 1.9 to 2.1 s for 1024 tokens in both; `cargo test --release` (8) and `a16 pool` pass.
  `tools/exact` rebuilt: it makes the short reference again bit for bit. `tools/probe` builds (not run). The x86 and NVIDIA builds don't compile this code; not run there.

- The server's built-in Radeon helps reading (`src/radeon`, in `main`): 148 tokens a second instead of 85, the same bits. Installed there on 2026-12-14 with
  `block = 512`; the former program, settings and sources are in `~/a16-backup` on it. Checked: `cargo test` (12), `api.py`, `agent.py`, `longchat.py`, a 53k chat
  (2.4 GB free at the least), a picture, a request with the key. The Zenbook gives its old bits. Not tested: the ThinkPad with this code; hours of use.

- With an NVIDIA card, keys in the computer's memory are fetched 128 bytes at a time (`keyf`), the same bits; and the cause of the slow long chats on the P1, its
  firmware's power limit (FINDINGS). `accuracy.sh` there: the same figures. Installed on the P1, with a 92k context (not filled: 59k was) and `tools/thinkpad`'s timer.

- The NVIDIA version (`src/gpu`): reading 320 to 355 tokens a second, writing 20 to 26 through the server, 64k context, pictures in 4.7 s. See README,
  FINDINGS ("The NVIDIA version") and PROJECT. Two changes reach all machines: a client that leaves is noticed within 0.25 s (`serve::next`), and
  a stopped read no longer waits for the rest's n-gram rows.

- The launcher (`src/gate.rs`, `a16 gate`): loads the model on demand, ends the engine when idle, API keys for other machines. On the owner's
  server it runs at boot as the user service `a16` on port 8090, in place of a llama.cpp one (`llama-switcher`, disabled, its files kept).
  Its settings there are in a file of their own outside the repository (64k context, 600 s).
- A client that leaves without having asked for a stream is noticed now (`serve::gone`).
- Branch `wvx` (merged): the x86-64 Linux version, for a Ryzen 5 6600H server. About twice llama.cpp's speed there. See README,
  FINDINGS ("The x86 version") and PROJECT.
- Branch `long-chats`: choosing attention's pools no longer slows long chats (reading +6 to 10%, writing +15 to 20% at 100k tokens, the
  same bits). Figures in FINDINGS. `settings.txt` names 192k and 256k; the default stays 128k.
- A trial of the NPU for reading, on branch `npu`: works, 4 to 7% faster, left out of `main`. Figures and pitfalls are in FINDINGS.
- `follow=1`: the server ends with its window, however that ends. Tested by closing the window and by killing its cmd.
- `settings.txt` for the context length, port, pictures and drafts.
- The comparison of this engine, ToRc and llama.cpp: `results/three-engines.txt`, README, FINDINGS.
- For agents' apps (JoltDesk): calls streamed as they are written, thinking levels, context and pictures in `/v1/models`, reading
  progress with the cached count, ids unique to each call, chats kept in spite of its permission note. Test: `scripts/agent.py`.
- Pictures: `src/vision.rs` (the tower), `src/image.rs` (decoding), pictures as token ids in `State`, the API and the chat page.
- A 128k context tried with 8k and 125k prompts.
- llama.cpp b13171 tuned on this laptop, and `scripts/compare.sh` extended to three engines.

## Files Changed

For the server's Radeon. New: `src/radeon/*`, `scripts/spv.sh`, `tools/radeontest`. Changed: `src/kern.rs`, `load.rs`, `main.rs`, `model.rs`, `settings-linux.txt`,
`.gitattributes`.

For the NVIDIA version. New: `src/gpu/*`, `src/nogpu.rs`, `build.rs`, `scripts/ptx.sh`, `settings-nvidia.txt`, `tools/cardtest`. Changed: `src/kern.rs`,
`load.rs`, `model.rs`, `run.rs`, `pool.rs`, `sys.rs`, `linux.rs`, `vision.rs`, `serve.rs`, `gate.rs`, `main.rs`, `x86/kern.rs`, `start.sh`.

For the Linux version. New: `src/arm/*` (the old kernels, moved), `src/x86/*`, `src/linux.rs`, `src/gate.rs`, `start.sh`, `settings-linux.txt`. Changed:
`src/kern.rs`, `attn.rs`, `delta.rs`, `vision.rs` (shared parts only), `model.rs` (its NEON loops are kernels now; `expert_batch` for x86), `pool.rs`,
`run.rs`, `load.rs`, `gguf.rs` (`done`), `main.rs` (`kern` for x86), `serve.rs`, `sys.rs`, `scripts/common.sh`.

Before that:
New: `src/vision.rs`, `src/image.rs`, `scripts/pictures.py`, `scripts/vision-check.py`, `tests/pictures`. Changed: `src/model.rs`
(`look`, `place`, `embed`, the n-gram ids), `src/run.rs` (`see`), `src/chat.rs`, `src/serve.rs`, `src/page.html`, `src/main.rs`
(`see`, `mmproj=`), `src/gguf.rs` (f16, 4-dimensional tensors), `scripts/compare.sh`, `scripts/writing.py`.

## Work in Progress

None. Branch `npu` is finished as a trial and not meant to be merged as it is.

## Known Issues

Pictures through the launcher: a message that starts with "make", "add", "change" and the like right after a picture is taken for an edit, also in a coding chat; "again" or
a question about the picture goes to Qwen4, which sees only the link; pictures are never deleted; Klein misspells longer lettering at 1024 and may leave out part of an edit.
Otherwise no known bugs. Not tested: battery power, other Qwen4-35B-A3B files, many clients at once. Accuracy on text is slightly below
ToRc's (KL 0.096 against 0.079 on short text, 0.086 against 0.064 past position 3,000).

## Verification, the server's Radeon (2026-12-14)

- `cargo test --release` there: 12 pass, `same_bits` among them. The chip on and off: the same 600 rows of logits, 4 a pass; 3 and 4 a pass alike; the same 300 tokens
  written as `main` before. `accuracy.sh` itself was not run: equal bits mean its figures stand.
- 24,000 tokens read in a row: 82 C. `heat=72`: 72 C. Through the server 16k tokens at 142 a second, 53k at 135.
- The first try with all experts in the driver's memory froze the machine, which had to be restarted (FINDINGS). The service came back by itself after that.

## Verification, NVIDIA version (2026-12-14)

On the ThinkPad P1, its processor held to 60% of its top clock:
- `accuracy.sh`: KL 0.0886 and 0.0822, top-1 519 and 515 of 600, the same bits for 1, 3 and 4 a pass, one hash for drafts 0, 1 and 3.
- The server: `api.py`, `longchat.py`, `agent.py`, `pictures.py`, `writing.py` right. A chat of 58,661 tokens: five of five notes, a right follow-up.
- Unloading when idle gives back all memory (14.3 GB free, the card empty); the launcher killed: its engine ends within a second.
- Hottest 83 C, least free memory 1.2 GB. Not tested: the full clock with `heat=` alone, hours of use, a restart, the chat page in a browser.

The other machines, against `main`: the Zenbook and the Ryzen server give the same bits (logits of 600 rows, a 4k prompt, 300 tokens written) at the same speed;
`cargo test --release` passes on both; on the Zenbook `accuracy.sh`, `api.py` and `longchat.py` too. The server there runs this version since 2026-12-14.

## Verification, Linux version (2026-12-13)

On the server:
- `cargo test --release`: 10 pass, three of them new (products against plain sums, rounding, DeltaNet blocks).
- `accuracy.sh`: KL 0.089 and 0.089, top-1 520 and 518 of 600, the same bits for 1, 3 and 4 a pass, one hash for drafts 0, 1 and 3.
- `api.py`, `longchat.py`, `pictures.py` with `QUICK=1`, `agent.py` through an SSH tunnel: all right. With `block` 1024 the next client waited
  45 s after one left while reading; with 256, and `serve::gone` for replies that are not streamed, 4 s.
- The launcher: keys (none, wrong, right), two requests at once, loading by request and by hand, unloading by hand and when idle, the engine
  killed from outside. A 16k prompt through the service: right speed. Not tested: a chat
  that fills the 64k context, and the full 10 minutes until it unloads (20 s were).
- The tower against the Zenbook's on one picture: 0.14% apart. `a16 pool`: 6.7 million jobs right. 8K prompt: peak 77 °C.

On the Zenbook, new build against the one before: the same bits (logits of 600 tokens, a 4k prompt and 200 tokens written, one picture), speed within
2 to 3%. `cargo test --release`: 7 pass. `api.py` through the launcher: right.
Not run again there: the long text of `accuracy.sh`, the other server scripts.

Not tested on the server: its chat page in a browser, hours of use. (A restart was, on 2026-12-14.)

## Verification, long chats (2026-12-13)

- `cargo test --release`: 7 pass, with a new one (`pools_picked`) that compares the fast choice with a full sort.
- `accuracy.sh` on the final build: KL 0.096 and 0.086, the same bits for 1, 3 and 4 a pass, one hash for all draft settings.
- Old and new in turn at 100k tokens of code: the same logits and ids.
- Servers with `ctx` 192k, 256k and 128k from a settings file: `scripts/bigchat.py` with 30,000 characters right on all three, `api.py`
  run on the first two. No context past 128k was filled.

## Verification, NPU trial and `follow=1` (2026-12-13)

- Branch `npu`: `accuracy.sh`'s long text with `npu=1 pt=17`: KL 0.088, top-1 531/600. With the NPU off, the last logits have the same
  hash as before. `cargo test --release`: 6 pass. The whole of `accuracy.sh` was not run there. Speed: FINDINGS.
- `follow=1`: the window closed, and its cmd killed: no server left either time.

## Verification, settings and comparison (2026-12-13)

- `cargo test --release`: 6 pass. Started from `settings.txt` with 64k, another port and no pictures: all taken; `ctx = lots`: named, not
  started; the file as published: 128k with pictures.
- `QUICK=1 scripts/compare.sh` in both orders. The long version has not been run with three engines.
- Open: why round 1 was slow (see FINDINGS).

## Verification, calls and progress (2026-12-13)

- `scripts/agent.py`: all right (a file of 8 kB in 2,648 pieces, at most 0.15 s apart; freed 1.3 s after a client left in a call).
- `cargo test --release`: 5 pass. `scripts/pictures.py` with `QUICK=1`: all right on this build; the full set passed on the one before.
- JoltDesk's own detection code against the server: levels, pictures and 131,072 context found. Not tried in its window.
- `accuracy.sh` was not run again: the forward pass was not touched.

## Verification, pictures and long context (2026-12-13)

- `bash scripts/accuracy.sh`: the same numbers as before pictures: KL 0.096 and 0.086, the same bits for 1, 3 and 4 a pass, one
  hash for all draft settings.
- `cargo test --release`: 4 tests pass.
- The tower against `vision-check.py` on three pictures: see FINDINGS.
- `scripts/pictures.py`: all right. Broken files, web addresses and extreme shapes: refused or answered sensibly. The chat page in a
  browser: a dropped picture and a question about it. Run again on the final decoder: all right.
- 128k: 125,001 tokens read, three of four hidden notes confirmed (the kept reply ends before the fourth), then a right follow-up.

## Verification, first version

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

Earlier in the same session, with the same engine code:
- Tokenizer against ToRc's on code, a novel, a changelog and odd Unicode: the same ids.
- Two rounds against ToRc in turn: reading 534–644 against 162–187 tokens a second, writing 46–65 against 24–28
  (`results/a16-vs-torc.txt`).
- The chat page in a browser: a question with thinking on, no console errors.

## Next Steps

- Mistral 5 Nano over both NVIDIA laptops: a real chat that fills 92k (a test text of 92,300 tokens worked; the owner's chats went up to 77,700). Why the Dell stays at 16 W when it has cooled to 77 degrees. A direct Thunderbolt link in TCP's place would now save
  little: swaps wait mostly for the other side's work.
- Pictures: once JoltDesk shows them (its own repository), try one from there and one through the owner's reverse proxy, and see that the link has the public address and https.
- The NVIDIA version on the second laptop (done 2026-12-18, above): if the owner wants, a lower clock (`max_perf_pct`) there instead of
  `heat=0`, and compare speed and temperature; a picture through the server there was not tried. On the P1 the owner made the lower clock permanent. It runs the v0.1.0 zip's build (checked with `accuracy.sh`, 2026-12-15).
0. On the server: a chat that fills 64k (53k left 2.4 GB free), and, only if the owner wants it, a higher `ttm.pages_limit` (FINDINGS, ideas).
1. Other quantizations only if the owner wants them. Unsloth's UD-Q4_K_M (the original weights, 35.2 GB, 4.99 bits a weight against
   5.47 here) needs IQ4_NL for the n-gram table, IQ4_XS experts, and Q5_K and BF16 dense tensors.
2. If better numbers are wanted: `scripts/compare.sh` without QUICK (over an hour, AC power, nothing else running). ToRc needs the
   model converted first (`torc convert-gguf`, about a minute, 36 GB).
3. Check llama.cpp's replies on the GPU before quoting its speed there as usable.
4. Fill a 192k or 256k context if the owner wants it: `scripts/bigchat.py <text> <characters>` reports the least free memory.
   Then the speed ideas at the end of `docs/FINDINGS.md`, one at a time, with `accuracy.sh` after each.
5. Later, as the owner wishes: a version for the Galaxy S26 Ultra. Memory is the main obstacle (24 GB here), and the kernels
   would have to be written for its NPU. Treat it as a separate engine that shares the design and the tests.

## Additional Context

- The owner runs a copy of `a16.exe` from the model's folder: a new build reaches it only when copied there. Ask first.
- Stage files by name, not `git add -A`: untracked `bench/`, `engine/`, `probe/` and `tok/` folders (early copies and test scripts) may
  lie in the owner's clone. They are not part of the project, and some hold machine paths.
- The model files are not in the repository; they can lie in its folder (see PROJECT.md).
- `scripts/accuracy.sh` makes its references on the first run (about 10 minutes) in `target/check`: about 1.1 GB, which stays. A run
  writes 2.3 GB more of dumps and removes them when 1, 3 and 4 a pass give the same bits.
- `scripts/compare.sh` needs the model converted to ToRc's format (36 GB).
