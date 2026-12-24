# AI Development Instructions

This project is developed using multiple AI coding agents, including Codex, Claude Code, OpenCode, and Pi Agent.

## Starting a session

Before making changes:

1. Read `.ai/PROJECT.md` for project architecture and historical decisions.
2. Read `.ai/HANDOFF.md` for recent work, open issues, and next steps.
3. Inspect relevant source files and `git status` to verify that the documented state is still accurate.
4. Continue from the latest confirmed project state instead of restarting work.

## During development

- Follow existing patterns and architecture.
- Prefer modifying existing code over unnecessary rewrites.
- Preserve unrelated user changes.
- Record important technical decisions, discoveries, and failed approaches in `.ai/PROJECT.md`.
- Treat actual source code and tests as the source of truth if documentation is outdated.

## Rules of this project

- The target is one model on three kinds of machine: the Zenbook A16, (asked for on 2026-12-13) a Ryzen 5 6600H server on Linux, and (2026-12-14)
  Linux laptops with a 4 GB NVIDIA card. (The server's built-in Radeon helps reading.) Also two image models, on the
  Zenbook only: the transformers of Ideogram 4.6 dev (since 2026-12-14) and Z-Image-Turbo (2026-12-16) (`a16 draw`, `src/dit.rs`), and (2026-12-20) Muse Glimmer 1.5 30B, on the Zenbook only (`src/glimmer.rs`). And (2026-12-21) the launcher can hand picture
  requests to stable-diffusion.cpp on the NVIDIA laptops (`src/paint.rs`; FLUX.2 Klein, Z-Image-Turbo, and since 2026-12-22 FLUX.3 Klein), and (2026-12-24) song requests to acestep.cpp (`src/song.rs`; ACE-Step 1.5). And (2026-12-23) Mistral 5 Nano, on the NVIDIA laptops only
  (`src/nano.rs`, `src/b32.rs`, `src/gpu/nano.rs`; both together: `src/gpu/pair.rs`, `src/nanochat.rs`). Don't add support for others unless asked. A change for one must leave the others' results the same, bit for bit.
- No dependencies: the crate uses only Rust's standard library and the system's own functions (Windows', or Linux's C library;
  NVIDIA's driver library or Vulkan is opened at run time if it is there).
- After any change to the forward pass, the kernels, the threads or drafting, run `bash scripts/accuracy.sh`. Its 1, 3 and 4
  tokens a pass must give the same bits, and replies must be the same with and without drafts. Compare its KL with the numbers
  in `.ai/PROJECT.md`; differences of 0.01 to 0.02 are noise.
- After a change to the shared kernels, check `a16 draw` too, with both image models: the same bits as before on the reference in `.ai/PROJECT.md`, or
  its accuracy against `scripts/ideogram-check.py`.
- Before trusting a new reference from `tools/exact`, check that it repeats a known one bit for bit.
- For a claim about speed, measure before and after in turn, on AC power, with nothing else heavy running.
- After a change to `src/gpu/kernels.cu` or `nano.cu`, run `bash scripts/ptx.sh` on a machine with `nvcc` and keep the new `.ptx` with it.
- After a change to `src/radeon`, run `bash scripts/spv.sh` on a machine with `glslc`, keep the new `.spv` files with it, and run `cargo test --release` on the
  server. Never let the engine take more driver's memory than `most` allows: it froze the server once.
- The model takes about 24 GB (with a card, all the memory that is free). Never load two at once, and stop any server you started.
- The repository is public. No machine paths with user names, e-mail addresses, keys or model files in commits.

## Ending a session

After completing a substantial task, or when asked to hand off:

1. Update `.ai/HANDOFF.md`.
2. Record what was completed and what remains unfinished.
3. Note all important files changed.
4. Document any known bugs or blockers.
5. Record the commands run and their results.
6. Write the specific next step another agent should take.

Keep handoff notes concise, accurate, and useful.
Do not claim work was tested unless the tests actually ran.
Never overwrite important previous findings without checking whether they are still relevant.
Never put passwords, API keys or private notes in these files.
