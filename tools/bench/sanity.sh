#!/usr/bin/env bash
# Short accuracy sanity - 20+20 gsm8k+mmlu on one engine load (~2 min); replaces the
# older 50+50 short check. Gate before a 500+500 run: proves the tokenizer, the launch and
# the prompt path on a small slice (the 20-item scores are a mixture, not a cell).
#
#   ./sanity.sh                             20+20 on the pinned engine/model below
#   ITEMS=10 ./sanity.sh                    shorter still (plumbing only)
#   EXE=build-gfx900/mi-scream ./sanity.sh  another build; update the pins to match
#
# The script REFUSES TO RUN unless the engine binary (path, sha256) and the GGUF (path,
# general.architecture, size, fingerprint) match the EXPECT_* pins below: a mismatch prints
# MODEL/ENGINE MISMATCH / REFUSING TO RUN and exits 3 before any prompt or GPU lease - the
# same failure the llama.cpp 500+500 cross-reference gives. Set EXPECT_EXE_SHA256 to pin
# the exact build. With gpu-lease installed the run is wrapped in it; without the tool the
# lease is skipped with a notice.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# ======================= expected engine / model (pins) ======================
EXE="${EXE:-$REPO/build-gfx900-q35/mi-scream}"
EXPECT_EXE="${EXPECT_EXE:-$REPO/build-gfx900-q35/mi-scream}"
EXPECT_EXE_SHA256="${EXPECT_EXE_SHA256:-}"      # sha256sum <bin> to pin the exact build
MODEL="${MODEL:-/media/ken/data/llm/Qwen4-35B-A3B-UD-Q4_K_XL.gguf}"
EXPECT_MODEL="${EXPECT_MODEL:-/media/ken/data/llm/Qwen4-35B-A3B-UD-Q4_K_XL.gguf}"
EXPECT_ARCH="${EXPECT_ARCH:-qwen4exp}"          # GGUF general.architecture
EXPECT_BYTES="${EXPECT_BYTES:-36239364256}"     # GGUF file size
EXPECT_FP="${EXPECT_FP:-498dc590a48e2f93a36bb6d0c94ea3674a698016f8b54e97ceb99054c6a721bd}"
# ============================ runtime parameters =============================
ITEMS="${ITEMS:-20}"                # 20+20; 10+10 for plumbing only
SETS="${SETS:-gsm8k,mmlu}"
VOCAB="${VOCAB:-}"                  # model's own vocab.json / merges.txt for accuracy.sh
MERGES="${MERGES:-}"
RUNNER_CMD="${RUNNER_CMD:-}"        # optional runner template; empty = accuracy.sh
LEASE="${LEASE:-1}"                 # 1 = wrap in gpu-lease when the tool is installed
LEASE_BIN="${LEASE_BIN:-}"          # gpu-lease path; empty = look on PATH; missing = skipped
CARDS="${CARDS:-0,1}"
LEASE_WAIT="${LEASE_WAIT:-3600}"
PYTHON="${PYTHON:-python3}"
# =============================================================================

ARGS=(--exe "$EXE" --model "$MODEL" --items "$ITEMS" --sets "$SETS"
      --expect-exe "$EXPECT_EXE" --expect-model "$EXPECT_MODEL"
      --expect-arch "$EXPECT_ARCH" --expect-bytes "$EXPECT_BYTES"
      --expect-fingerprint "$EXPECT_FP")
[ -n "$EXPECT_EXE_SHA256" ] && ARGS+=(--expect-exe-sha256 "$EXPECT_EXE_SHA256")
[ -n "$VOCAB" ] && ARGS+=(--vocab "$VOCAB")
[ -n "$MERGES" ] && ARGS+=(--merges "$MERGES")
[ -n "$RUNNER_CMD" ] && ARGS+=(--runner-cmd "$RUNNER_CMD")

# Fail fast: check the engine/model identity BEFORE queueing for the cards.
"$PYTHON" "$HERE/sanity.py" --precheck "${ARGS[@]}" || exit $?

# Every GPU job on the shared box runs under gpu-lease. The marker var stops the recursion
# once we are inside the lease. If gpu-lease is not installed the lease is skipped with a
# notice and the run proceeds without one.
if [ "$LEASE" = "1" ] && [ -z "${BENCH_SANITY_LEASED:-}" ]; then
  if [ -z "$LEASE_BIN" ]; then
    LEASE_BIN="$(command -v gpu-lease 2>/dev/null || true)"
  fi
  if [ -n "$LEASE_BIN" ] && [ -x "$LEASE_BIN" ]; then
    NOTE="sanity $(basename "$MODEL") items=${ITEMS}"
    exec env BENCH_SANITY_LEASED=1 "$LEASE_BIN" run --cards "$CARDS" --wait "$LEASE_WAIT" \
        --ttl 7200 --note "$NOTE" -- bash "$HERE/sanity.sh" "$@"
  else
    echo "gpu-lease: not installed ('gpu-lease' not found${LEASE_BIN:+ at $LEASE_BIN}) —" \
         "skipping the card lease and running without one" >&2
  fi
fi

exec "$PYTHON" "$HERE/sanity.py" "${ARGS[@]}"
