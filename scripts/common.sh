# Paths for the test scripts (Git Bash). Override any of them in the environment.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -W)
A16=${A16:-$ROOT/target/release/a16.exe}
EXACT=${EXACT:-$ROOT/tools/exact/target/release/a16-exact.exe}
A16_MODEL=${A16_MODEL:-$(cygpath -m "$USERPROFILE")/Documents/Models/Qwen4-35B-Atomic/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf}
# logits dumps go here, about 600 MB each
WORK=${WORK:-$ROOT/target/check}
TOK=$ROOT/tests/tokens
mkdir -p "$WORK"
[ -f "$A16_MODEL" ] || { echo "no model at $A16_MODEL: set A16_MODEL to the first .gguf part"; exit 1; }
