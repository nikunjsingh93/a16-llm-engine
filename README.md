# a16-llm-engine

An LLM inference engine written from scratch in Rust for exactly **one model**: Qwen4-35B-A3B at Q4, on
an ASUS Zenbook A16 (Snapdragon X2 Elite Extreme, 48 GB), and since on [a Linux server](#on-a-linux-server-x86-64-with-avx2) and on [Linux laptops with a 4 GB NVIDIA card](#on-a-linux-laptop-with-a-4-gb-nvidia-card) too.
It has no dependencies, and uses the CPU only, except on those laptops and for reading on that server. A chat page and
an OpenAI-style API are built in, and both take pictures.

## Download a build

[Releases](https://github.com/nikunjsingh93/a16-llm-engine/releases) has zips with the engine built, so nothing has to be
compiled. Unzip one, put the model's files in that folder (both `.gguf` parts, and the `mmproj` file for pictures), and start it:
`start.cmd` on Windows, `./start.sh` on Linux. Then open <http://127.0.0.1:8190>.

| Zip | For | Built on |
|---|---|---|
| `a16-windows-arm64.zip` | Windows 11 on a Snapdragon X2 (needs SME; not for the X1) | the Snapdragon X2 Elite Extreme above, for that processor |
| `a16-linux-x64.zip` | Linux on x86-64 with AVX2 (glibc 2.39 or newer, e.g. Ubuntu 24.04), with a Radeon in the processor or a 4 GB NVIDIA card, or neither | the Ryzen 5 6600H server, for any AVX2 processor (`x86-64-v3`) |

The Windows build is made for its processor (`target-cpu=native`) and may not start on another ARM chip. The Linux one was
checked on both Linux machines below: on the server `accuracy.sh` gives the figures recorded there (KL 0.089, the same bits,
one reply for all draft settings) at 19 tokens a second, and on the ThinkPad it wrote 22 tokens a second through its NVIDIA card.
If a build does not start on yours, build it yourself (below).

## Run it

```powershell
git clone https://github.com/nikunjsingh93/a16-llm-engine
cd a16-llm-engine
cargo build --release
```

Put the model's files in this same folder: both `.gguf` parts, and the `mmproj` file if you want pictures. Nothing has to be
converted or set. Then start it and open <http://127.0.0.1:8190> after about 20 to 45 seconds:

```powershell
.\start.cmd
```

Files you keep elsewhere are found too if they are in `Documents\Models\Qwen4-35B-Atomic`, or if `A16_MODEL` names the first part.

Ctrl+C or closing the window stops it; nothing is left running. **To change the context length, port and so on, edit [settings.txt](settings.txt)** and start it again. Numbers
may be written as `128k`; a wrong line is named and nothing starts. Options can also go after the command, and win over the file:
`.\start.cmd ctx=65536 drafts=0`.

| Option | Default | |
|---|---|---|
| `port=` | 8190 | |
| `ctx=` | 128k in settings.txt, else 32768 | the longest chat, in tokens, up to 262144 (filled only up to 131072 in tests) |
| `drafts=` | 3 | the most tokens guessed ahead when writing; 0 turns drafting off |
| `mmproj=` | the `mmproj*` file beside the model | the vision file; `off` for none |
| `most=` | 1024 | the most tokens a picture may take (64 to 4096); larger pictures are scaled down |
| `follow=` | 1 in start.cmd, else 0 | 1: the server ends when the program that started it ends |
| `block=` | 2048 | tokens read at a time |
| `pt=`, `dt=` | 18, 12 | threads for reading and for writing |
| `card=`, `ram=`, `heat=` | on, 0, 94 | with an NVIDIA card or a built-in Radeon: `off` leaves it out; GB of memory for experts, the others come from the SSD (x86 only; 0: with an NVIDIA card what is free, without one all); the hottest the processor may get, in °C (0: no limit) |

If the linker fails with error 1104, the folder's path is too long: clone to a shorter one.

## What you need

- A Snapdragon X2 Elite Extreme laptop (18 cores, SME, i8mm) with 48 GB, running Windows 11. The thread layout is fixed to
  this chip; other ARM chips are untested. (Or one of the Linux machines below.)
- About 24 GB of free memory (30 GB for a full 128k context) and 39 GB of disk, on an SSD.
- The model as GGUF in two parts. It was made and tested with
  `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf` and its second part (the "Atomic" Q4_K_M). The model is not
  in this repository: it is AtomicChat's AD-Q4_K_M on Hugging Face. Other Qwen4-35B-A3B files work only if their tensors have the types described in
  [.ai/PROJECT.md](.ai/PROJECT.md).
- For pictures, its vision file, `mmproj-Qwen4-35B-A3B-F16.gguf`, in the same folder. Without it the engine reads text only.
- To build: [Rust](https://rustup.rs) for `aarch64-pc-windows-msvc` and the Visual Studio C++ build tools for ARM64.

## Speed

Against [ToRc](https://github.com/Rendeverance/ToRc) v0.1.12 (CPU, GPU and NPU) and
[llama.cpp](https://github.com/ggml-org/llama.cpp) b13171 of 11 December 2026 (CPU, 18 threads reading and 12 writing, with its
`draft-mtp` drafting), on the same laptop with the same weights, client and prompts, one engine at a time. Two short rounds, the
second in reverse order. Tokens a second, round 1 / round 2:

| | llama.cpp | ToRc | this engine |
|---|---|---|---|
| Reading, 1k prompt | 131 / 134 | 121 / 160 | **509 / 597** |
| Reading, 4k prompt | 127 / 133 | 106 / 170 | **342 / 336** |
| Writing, five chat prompts | 25 / 26 | 25 / 27 | **29 / 48** |
| A question about a picture with text, seconds | 6.2 / 6.2 | 5.8 / 4.3 | **3.0 / 2.0** |
| Four questions about pictures | all right | all right | all right |

These rounds show this engine and ToRc below what they reach otherwise; why round 1 was the slower one is not known.
Right after another
engine has filled the memory, this one's 14 GB lookup table has to come back from the SSD. On its own straight afterwards, the same
build read 1k and 4k prompts at **605–639** and wrote the same chat prompts at **53** (its first read after the start: 328).

A longer comparison with ToRc the night before, five prompt sizes and ten chat prompts, two rounds in turn:

| | ToRc | this engine |
|---|---|---|
| Reading, prompts of 538 to 16,143 tokens | 162–187 | **534–644** |
| Writing, benchmark texts | 24–28 | **46–65** |
| Writing, ten ordinary chat prompts | 26 | **55** |

Every run is in [results/three-engines.txt](results/three-engines.txt) and [results/a16-vs-torc.txt](results/a16-vs-torc.txt).
Writing without drafts runs at about 35. llama.cpp on the GPU (OpenCL) read 336 and wrote 4.4 tokens a second in one short run that
printed internal errors of the driver's; its replies were not checked.

**Long context.** A 128k context (`ctx=131072`) does not slow an 8k prompt: 581–618 reading and 54–55 writing. A prompt of
125,001 tokens was read at 470 and answered at 41.5, and three of the four notes hidden in it were given rightly
before the part of the reply that was kept ended; a follow-up began after 0.2 s. That took about
30 GB of memory.

**Pictures.** A 1024 x 768 picture takes about 1.3 s to encode (768 tokens), after which it is read like text. ToRc's vision tool
takes about 7 s for the same one.

Accuracy is close to ToRc's, slightly behind it; llama.cpp's was not measured. Both are compared with the same model without 8-bit rounding, over 600 tokens
(top-1 is how often the likeliest next token is the same; KL is the distance, lower is better):

| | ToRc | this engine |
|---|---|---|
| Start of a text | KL 0.079, top-1 537 | KL 0.096, top-1 522 |
| Past position 3,000 | KL 0.064, top-1 532 | KL 0.086, top-1 530 |

How it works, what was tried, and what the numbers do and don't show: [docs/FINDINGS.md](docs/FINDINGS.md).

## On a Linux server (x86-64 with AVX2)

The same engine also runs on a Ryzen 5 6600H (6 cores, 32 GB of DDR5, Ubuntu, the processor's boost off against heat), with kernels of
its own. Tokens a second there, with the same model file:

| | llama.cpp b12973 | this engine |
|---|---|---|
| Reading | 42 | **135–148** (85 without the graphics chip) |
| Writing, benchmark texts | 11.4 | **18–19** (14 without drafts; 27 on one text) |
| Writing, chat prompts through the server | not measured | **20–25** |

llama.cpp was measured with its own benchmark and without drafting, not with the same prompts. Accuracy is the same as on the laptop: KL 0.089 on
both texts. It takes 24 to 27 s to load, about 25 GB of memory, and reached 82 °C (77 °C without the chip).

The graphics chip inside that processor (Radeon 660M) takes a share of the work when reading, through Vulkan, and changes no result by a bit. It needs
Mesa's Vulkan driver and a user who may use it (group `render`); without them, or with `card = off`, the processor does it all. The figures are for 512 tokens at a time (`block`).

To leave more memory to other programs, `ram = 17` keeps 17 GB of the 22.5 GB of experts in memory and takes the others from the SSD when they are
needed (23 GB more disk: the first start makes a file beside the model). No result changes by a bit. Measured there with an SSD of 1.3 GB/s, `block = 1024`:

| | all in memory | `ram = 17` |
|---|---|---|
| Least memory left free, 38k tokens of chat | 2.2 GB | **7.9 GB** |
| Reading, 38k tokens through the server | 140 | 141 |
| Writing, benchmark text / chat | 18.8 / 23.6 | 17.5 / 20.3 |
| Loading | 27 s | 16 s |

With Rust and a C compiler installed:

```bash
cargo build --release
./start.sh          # settings are in settings-linux.txt; the model is found here, in ~/Models/Qwen4-35B-Atomic, or by A16_MODEL
```

`start.sh` runs a launcher (`a16 gate`): a small process that is always there. It loads the model when a request comes (about 24 s) and ends the
engine after `idle` seconds without one (600), which frees its memory. `POST /models/load` and `/models/unload` do it by hand.
`/v1/models` says which state it is in.

The launcher can also make pictures, with [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) and FLUX.2 Klein 4B, FLUX.3 Klein or Z-Image-Turbo (a card with 4 GB is enough; see
the end of `settings-nvidia.txt`). Ask in a chat: "Create an image of a red boat, 512, 16:9", "Use flux 3 to create a picture of ..." (or klein, or z image), then "make it night". It unloads the
model meanwhile and answers with a link to the picture. Without a size and shape: 1024 and 3:2; at most 1792 ("2k": the longer side
2048). With Real-ESRGAN's weights (`upscaler`), "make it 2k", "upscale it" (4k) or "upscale 2x" makes a finished picture larger, up to four times.

And songs, with [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp) and ACE-Step 1.5 Turbo (`acestep` in `settings-nvidia.txt`; 4 GB are enough, also for the larger XL Turbo as Q5_K_M, up to about 3:45; with `acelong` a smaller model makes the longer ones). Ask in a chat: "Make a sad country song
about losing my truck, 2 minutes", then "make it faster". The model writes the words, leaves memory, and the reply links to an MP3 (at most 4 minutes, or 10 with `acelong`: "make a longer song about ...", "make it longer"; 90 seconds of song take about a minute, and
the writing 40 s more). "Make some relaxing piano music" is played without a singer. To have your own words sung, put them after "Lyrics:", and the style before it. "Write a song" still gets words alone.

It listens on that machine only, unless `host = 0.0.0.0` and `key = <file with an API key>` are set. Then clients send the key as OpenAI's do
(`Authorization: Bearer ...`), and the chat page asks for it once. The key travels unencrypted over plain HTTP: on a network you
don't trust, use an SSH tunnel or an HTTPS proxy.

To start it at boot, as a systemd user service (and once `loginctl enable-linger`): `~/.config/systemd/user/a16.service` with

```ini
[Service]
Environment=A16_SETTINGS=%h/my-settings.txt
ExecStart=%h/a16-llm-engine/start.sh
Restart=on-failure
OOMScoreAdjust=500
[Install]
WantedBy=default.target
```

then `systemctl --user enable --now a16`.

## On a Linux laptop with a 4 GB NVIDIA card

The card holds the dense part of the model and the chat, and the processor and the card share the experts. Those that find no room in memory are
fetched from the SSD, so 16 GB are enough. Measured on a ThinkPad P1 Gen 3 (i7-10750H, Quadro T2000 Max-Q with 4 GB, 16 GB of memory), its
processor held to about 3 GHz against heat:

| | llama.cpp b12973, as it was set up there | this engine |
|---|---|---|
| Reading, prompts of 4,000 to 16,000 tokens | 48–53 | **320–355** |
| Writing, through the server | 7–14 | **20–26** |
| A 1024 x 960 picture | not measured | 4.7 s |

(llama.cpp ran another Q4 file of the same model, and not the same prompts.) A 58,661-token chat was read at 285, and all five notes hidden in it were found; with 59,000 tokens it writes at 23 to 25.
Accuracy: KL 0.089 and 0.082, as on the other machines.

It is built and started as on the server; `start.sh` sees the card and uses [settings-nvidia.txt](settings-nvidia.txt) (64k context). Needed: NVIDIA's
driver (no CUDA toolkit), 5 GB of free memory at the least, and a fast SSD with **62 GB**: the first start writes the experts to a file of 22.5 GB
beside the model. It takes all the memory that is free but about 1.5 GB, and gives it back after `idle` seconds. More memory means fewer waits for the SSD.

`heat = 94` in the settings slows the engine down before the processor gets hotter than that. At its full clock this laptop heats up faster than a program
can react, so a lower clock is the better cure, and costs little speed because the memory is the limit:

```bash
echo 60 | sudo tee /sys/devices/system/cpu/intel_pstate/max_perf_pct     # until the next restart
```

This ThinkPad's firmware also lowers the processor to 5 W when the board gets hot, and forgets to undo it, which halves the writing speed. `tools/thinkpad` holds a small
systemd timer that has the limit set anew once the laptop has cooled.

## API

`http://127.0.0.1:8190/v1/chat/completions`, as OpenAI's: streaming, `tools`, `stop`, `temperature`, `top_p`, `top_k`,
`min_p`, `seed`, `max_tokens`, and `reasoning_effort` (`off`, `low`, `high`, `xhigh`). Also `/v1/models` and `/health`.
Replies carry `timings` with the speeds and the number of prompt tokens kept from before. Tool calls are streamed while they are
written, so a long file shows as it comes. With `return_progress` a stream also reports how much of the prompt is read and
how much was cached, as llama.cpp's does. `/v1/models` names the context, pictures and thinking levels (`low`, `high`, `xhigh`).

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Why is the sky blue?" }); reasoning_effort = "off" } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8190/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

Pictures are JPEG or PNG, sent in the message as OpenAI's `image_url` parts holding the data itself
(`data:image/png;base64,...`); web addresses and file paths are refused. The chat page takes them by button, paste or drop, in any
format the browser reads.

It answers this computer only (the Linux launcher can let others in, with a key), one reply at a time (others wait).

## Muse Glimmer 1.5 30B

On the Zenbook, `a16 serve` also runs Meta's Muse Glimmer 1.5 30B (its own INT4 GGUF in Q4_K, not other quantizations): text, thinking, tool calls and pictures,
with the same server and chat page. Put `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, the `dflash` file (its drafter) and the `mmproj` file in one folder:

```powershell
.\target\release\a16.exe serve C:\path\to\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf ctx=131072 port=8191
```

It is a dense model, so each pass reads all its weights, and the engine checks up to 31 guesses in a pass (`guesses=`, the engine picks how many are worth it).
They never change a reply with temperature 0. Tokens a second, seven prompts of 400 tokens in two rounds in turn with llama.cpp b13527 and the same drafter, on the same processor:

| | a16 | llama.cpp |
|---|---|---|
| reading 2,600 tokens | 171 | 45 |
| writing code | 33 | 13 |
| writing an explanation | 21 | 9 |
| writing a story | 16 | 8 |
| all seven prompts | 26 | 11 |

## Pictures with Ideogram 4.6 dev and Z-Image-Turbo

On the Zenbook, a16 also runs the image transformers of Ideogram 4.6 dev (Q4_K_M GGUF) and Z-Image-Turbo (Q4_K), the slow part
of making a picture (`a16 draw`, formerly `a16 ideogram`, which still works; the model file says which it is). [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s `sd-cli` still reads the prompt (about 3 s)
and decodes the picture (about 5 s at 512, 19 s at 1024); `scripts/ideogram-draw.py` joins the three:

    python scripts/ideogram-draw.py <folder with engine/sd-cli.exe, weights/ and loras/> "a prompt" out.png [--steps 12] [--seed 42] [--fast]

An app making several pictures can keep the model loaded with `a16 draw serve model=<gguf> [lora=...] [idle=120]` and send
it jobs on its input, a line each with tab-separated `cond= start= sigmas= out= [ref=]`; it answers `done` or `error: ...`.

One 66-token prompt, square pictures:

| | a step | whole picture |
|---|---|---|
| 512 x 512, `sd-cli` on the Adreno (OpenCL) | 7.5 s | 105 to 112 s (12 steps) |
| 512 x 512, `a16 ideogram` | 2.3 to 2.7 s | 42 s (12 steps) |
| 512 x 512, `a16 ideogram` with the 2-step add-on (`--fast`) | 2.8 s | 19 s |
| 1024 x 1024, `sd-cli` on the Adreno | 94 s | about 20 min (12 steps, not finished) |
| 1024 x 1024, `a16 ideogram` | 10.2 s | 3 min 34 s (12 steps) |
| 1024 x 1024, `a16 ideogram --fast` | 11 s | 1 min 41 s |
| 1024 x 1024, `a16 ideogram`, faster decoding and products (2026-12-15) | 9.6 s | 1 min 51 s (8 steps, prompt to picture) |
| 1024 x 1024, `a16 ideogram --fast`, the same (2026-12-15) | 10 s | 40 to 42 s (prompt read before) |
| 2048 x 1536 (2026-12-16) | 45 s (57 s that morning) | about 7 min 30 s (8 steps, calculated) |
| 2048 x 1536 edit of a photo with the add-on (2026-12-16) | 65 s | 4 min 18 s |

Z-Image-Turbo, 6 steps:

| | a step | whole picture |
|---|---|---|
| 512 x 512, `sd-cli` on the Adreno | about 7 s | 48 s |
| 512 x 512, `a16 draw` | 1.5 s | about 20 s (calculated) |
| 1024 x 1024, `sd-cli` on the Adreno | 31 s | about 4 min 25 s |
| 1024 x 1024, `a16 draw` | 7.1 to 7.5 s, up to 9 | 1 min 17 s |
| 2048 x 1536, `a16 draw` | 39 s | about 6 min (calculated) |

**LoRA files** (plain LoRA in safetensors, for either model) are worked into the weights while loading: `lora=<file> strength=0.8`,
as many as wanted. The names of diffusers, ComfyUI, ai-toolkit and kohya are understood; a file for another model, or a LoKr, LoHa or
DoRA file, is refused.

The whole-picture times of Ideogram above decoded in about 70 s at 1024; with direct convolution (`conv_direct_mode = "on"` on `load_vae`)
it takes 19 s, the same pixels to within 1 in 255. Decoding in tiles took 48 s but changed the colours.
The pictures look like `sd-cli`'s.

To edit a picture, give `a16 ideogram run` its latent as `ref=<npy>` (`vae_to_dit_latents(vae, vae_encode(vae, photo, ...,
posterior = "mode"))` in sd-cli, at the new picture's size) and say the change in the prompt, e.g. "Replace the white bus on the
right with a yellow taxi. Keep everything else the same." Vaguer prompts were copied unchanged. The photo adds a quarter as many
tokens as the picture has: 8 steps at 1024 x 768 took 1 min 55 s in all. The add-on is less sure of lettering at 512; at 1024 its lettering was good. At 2048 x 1536 the add-on misspelt a sign that 8 steps got right; decode that size in tiles of about 768 px with an overlap of 0.125 (whole, `sd-cli` fails on the Adreno).

## Tests

In Git Bash. The scripts find the model as `start.cmd` does.

| | |
|---|---|
| `cargo test --release` | picture decoding against Pillow, broken files, picture sizes |
| `target/release/a16.exe pool` | the threads, a minute of small jobs |
| `bash scripts/accuracy.sh` | accuracy against arithmetic without rounding; needs `tools/exact` built |
| `bash scripts/speed.sh` | speed without the server |
| `python scripts/api.py` | the running server: follow-ups, code, thinking, tools |
| `python scripts/agent.py` | the running server as an agent's app uses it: streamed calls, progress, kept chats, cancelling |
| `python scripts/longchat.py` | the running server: recall in 16,000 tokens, kept state, a client that leaves |
| `python scripts/pictures.py` | the running server: questions about pictures it makes (needs Pillow) |
| `python scripts/ideogram-check.py` | Ideogram's transformer against a numpy version (needs numpy), with `a16 ideogram run ... dump=` |
| `python scripts/vision-check.py` | the vision tower against a numpy version (needs numpy and Pillow) |
| `bash scripts/compare.sh` | this engine, ToRc and llama.cpp in turn: over an hour, or a quarter of one with `QUICK=1` |

## Limits

- One language model, three kinds of machine, and one image model on the Zenbook. No video or sound, no batching of several users.
- It is new: one serious bug was found and fixed on its first day (see the findings), and there may be more.
- Not tested: battery power. Interlaced PNGs and CMYK JPEGs are refused by the API, and a photo's rotation mark is ignored there
  (the chat page handles both).

## Credits

The model is Qwen's. ToRc was the reference for correctness and speed, and reading its source gave the tokenizer's and the
chat format's details. The picture decoder is adapted from ToRc's, and one data table comes from llama.cpp: see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). The engine
was written by Claude (Anthropic) in Claude Code, at the request of the repository's owner.

## License

[MIT](LICENSE). The third-party parts keep their own licenses, in the notices above.
