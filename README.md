# a16-llm-engine

An LLM inference engine written from scratch in Rust for exactly **one model on one machine**: Qwen4-35B-A3B at Q4, on
an ASUS Zenbook A16 (Snapdragon X2 Elite Extreme, 48 GB). It runs on the CPU only and has no dependencies. A chat page and
an OpenAI-style API are built in.

## Speed

Compared with [ToRc](https://github.com/Rendeverance/ToRc) v0.1.12 (CPU + GPU + NPU settings) on the same laptop, the same
weights, client and prompts. The two ran in turn, two rounds each, on AC power. Tokens a second:

| | ToRc | this engine |
|---|---|---|
| Reading, prompts of 538 to 16,143 tokens | 162–187 | **534–644** |
| Writing, benchmark texts | 24–28 | **46–65** |
| Writing, ten ordinary chat prompts | 26 | **55** |

Writing without drafts runs at about 35. Every run is in [results/a16-vs-torc.txt](results/a16-vs-torc.txt).
There is no comparison with llama.cpp: the copy at hand did not know this model's tokenizer and could not load it.

Accuracy is close to ToRc's, slightly behind it. Both are compared with the same model without 8-bit rounding, over 600 tokens
(top-1 is how often the likeliest next token is the same; KL is the distance, lower is better):

| | ToRc | this engine |
|---|---|---|
| Start of a text | KL 0.079, top-1 537 | KL 0.096, top-1 522 |
| Past position 3,000 | KL 0.064, top-1 532 | KL 0.086, top-1 530 |

How it works, what was tried, and what the numbers do and don't show: [docs/FINDINGS.md](docs/FINDINGS.md).

## What you need

- A Snapdragon X2 Elite Extreme laptop (18 cores, SME, i8mm) with 48 GB, running Windows 11. The thread layout is fixed to
  this chip. It will not run on x86, and other ARM chips are untested.
- About 24 GB of free memory and 39 GB of disk, on an SSD.
- The model as GGUF in two parts. It was made and tested with
  `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf` and its second part (the "Atomic" Q4_K_M). The model is not
  in this repository. Other Qwen4-35B-A3B files work only if their tensors have the types described in
  [.ai/PROJECT.md](.ai/PROJECT.md).
- To build: [Rust](https://rustup.rs) for `aarch64-pc-windows-msvc` and the Visual Studio C++ build tools for ARM64.

## Run it

```powershell
git clone https://github.com/nikunjsingh93/a16-llm-engine
cd a16-llm-engine
cargo build --release
```

Tell it where the first part of the model is, unless it is in `Documents\Models\Qwen4-35B-Atomic`:

```powershell
$env:A16_MODEL = "D:\models\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"
```

Then start it and open <http://127.0.0.1:8190> after about 20 seconds:

```powershell
.\start.cmd
```

Ctrl+C stops it. Options go after the command: `.\start.cmd ctx=65536 drafts=0`.

| Option | Default | |
|---|---|---|
| `port=` | 8190 | |
| `ctx=` | 32768 | the longest chat, in tokens (tested up to about 16,000) |
| `drafts=` | 3 | the most tokens guessed ahead when writing; 0 turns drafting off |
| `block=` | 2048 | tokens read at a time |
| `pt=`, `dt=` | 18, 12 | threads for reading and for writing |

If the linker fails with error 1104, the folder's path is too long: clone to a shorter one.

## API

`http://127.0.0.1:8190/v1/chat/completions`, as OpenAI's: streaming, `tools`, `stop`, `temperature`, `top_p`, `top_k`,
`min_p`, `seed`, `max_tokens`, and `reasoning_effort` (`off`, `low`, `high`, `xhigh`). Also `/v1/models` and `/health`.
Replies carry `timings` with the speeds.

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Why is the sky blue?" }); reasoning_effort = "off" } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8190/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

It answers this computer only, text only, one reply at a time (others wait).

## Tests

In Git Bash. The scripts find the model by `A16_MODEL`.

| | |
|---|---|
| `target/release/a16.exe pool` | the threads, a minute of small jobs |
| `bash scripts/accuracy.sh` | accuracy against arithmetic without rounding; needs `tools/exact` built |
| `bash scripts/speed.sh` | speed without the server |
| `python scripts/api.py` | the running server: follow-ups, code, thinking, tools |
| `python scripts/longchat.py` | the running server: recall in 16,000 tokens, kept state, a client that leaves |
| `bash scripts/compare.sh` | speed against ToRc, in turn |

## Limits

- One model, one machine. No images, no batching of several users.
- It is new: one serious bug was found and fixed on its first day (see the findings), and there may be more.
- Not tested: chats past about 16,000 tokens, battery power.

## Credits

The model is Qwen's. ToRc was the reference for correctness and speed, and reading its source gave the tokenizer's and the
chat format's details. One data table comes from llama.cpp: see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). The engine
was written by Claude (Anthropic) in Claude Code, at the request of the repository's owner.

## License

[MIT](LICENSE). The third-party parts keep their own licenses, in the notices above.
