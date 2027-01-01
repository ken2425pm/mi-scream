#!/usr/bin/env bash
# llama.cpp cross-reference for the 500+500 accuracy sets (gsm8k + mmlu).
# Runs the same questions, max_new and extraction that accuracy.sh scores - imported from
# tests/regression.py - through llama-server's raw /completion endpoint at temperature 0.
#
#   ./llamacpp_crossref.sh                 full 500+500 on the pinned model below
#   ITEMS=20 ./llamacpp_crossref.sh        short smoke (20 per set)
#   ATTACH=1 ./llamacpp_crossref.sh        use a llama-server already listening on $PORT
#
# The script REFUSES TO RUN unless the engine (llama-server build/commit) and the model
# (path, GGUF architecture, size, fingerprint, served model path) match the EXPECT_* pins
# below; a mismatch prints MODEL/ENGINE MISMATCH and exits 3 before any prompt is sent or
# any card is leased. To score a different model, edit the EXPECT_* block to that model's
# values (MODEL defaults to EXPECT_MODEL) - the "identity:" lines it prints are the values
# to copy in.
#
# Results: $REPO/results/llamacpp/<model>-<UTC>/{manifest.json,summary.txt,answers_*.json}
# and one row per run in results/llamacpp/summary.jsonl. Anything set in the environment
# wins over the defaults below, so a one-off override needs no edit.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# ======================= expected engine / model (pins) ======================
EXPECT_MODEL="${EXPECT_MODEL:-/media/ken/data/llm/Qwen4-35B-A3B-UD-Q4_K_XL.gguf}"
EXPECT_ARCH="${EXPECT_ARCH:-qwen4exp}"          # GGUF general.architecture
EXPECT_BYTES="${EXPECT_BYTES:-36239364256}"     # GGUF file size
EXPECT_FP="${EXPECT_FP:-498dc590a48e2f93a36bb6d0c94ea3674a698016f8b54e97ceb99054c6a721bd}"
EXPECT_SHA256="${EXPECT_SHA256:-}"              # full-file sha256; empty = skip (slow on a HDD)
EXPECT_SERVER_COMMIT="${EXPECT_SERVER_COMMIT:-0bc838c75}"  # llama-server --version "commit <hash>"
# ============================ runtime parameters =============================
MODEL="${MODEL:-$EXPECT_MODEL}"     # a different MODEL than the pins above fails the check
SERVER="${SERVER:-/home/ken/llama.cpp/build/bin/llama-server}"
PORT="${PORT:-8099}"
SETS="${SETS:-gsm8k,mmlu}"          # gsm8k, mmlu, or both
ITEMS="${ITEMS:-0}"                 # 0 = all 500 per set; 20 = smoke
# Placement: Qwen4-35B-A3B UD-Q4_K_XL is 36.2 GB, so its 11.5 GB per_layer_token_embd PLE
# table goes to host RAM to fit the 2x16 GB MI-25 pair (operator-verified, see the wiki
# page per720-thermal-ladder-2026-12-04). Edit for another model's placement.
SERVER_ARGS="${SERVER_ARGS:--ngl all -sm tensor -ot per_layer_token_embd=CPU --load-mode mlock -fit off -c 8192 -b 2048 -ub 512 -np 1 -t 12}"
LEASE="${LEASE:-1}"                 # 1 = wrap the run in gpu-lease when the tool is installed
LEASE_BIN="${LEASE_BIN:-}"          # gpu-lease path; empty = look on PATH; missing = skipped
CARDS="${CARDS:-0,1}"               # cards to lease; also pins ROCR_VISIBLE_DEVICES
LEASE_WAIT="${LEASE_WAIT:-3600}"    # seconds to wait in the card queue (0 = fail if busy)
LOAD_TIMEOUT="${LOAD_TIMEOUT:-1800}" # seconds to wait for the model to load
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-1800}"  # per-request HTTP timeout (s)
ATTACH="${ATTACH:-0}"               # 1 = do not launch llama-server; use $PORT as-is
PYTHON="${PYTHON:-python3}"
# =============================================================================

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ARGS=(--model "$MODEL" --server "$SERVER" --port "$PORT" --sets "$SETS" --items "$ITEMS"
      --server-args "$SERVER_ARGS" --load-timeout "$LOAD_TIMEOUT"
      --request-timeout "$REQUEST_TIMEOUT" --repo "$REPO"
      --expect-model "$EXPECT_MODEL" --expect-arch "$EXPECT_ARCH"
      --expect-bytes "$EXPECT_BYTES" --expect-fingerprint "$EXPECT_FP"
      --expect-server-commit "$EXPECT_SERVER_COMMIT")
[ -n "$EXPECT_SHA256" ] && ARGS+=(--expect-sha256 "$EXPECT_SHA256")
[ "$ATTACH" = "1" ] && ARGS+=(--attach)

# Fail fast: check the engine/model identity BEFORE queueing for the cards.
"$PYTHON" "$HERE/llamacpp_crossref.py" --precheck "${ARGS[@]}" || exit $?

# Every GPU job on the shared box runs under gpu-lease. The marker var stops the recursion
# once we are inside the lease. If gpu-lease is not installed the lease is skipped with a
# notice and the run proceeds without one.
if [ "$LEASE" = "1" ] && [ "$ATTACH" != "1" ] && [ -z "${LLAMACPP_CROSSREF_LEASED:-}" ]; then
  if [ -z "$LEASE_BIN" ]; then
    LEASE_BIN="$(command -v gpu-lease 2>/dev/null || true)"
  fi
  if [ -n "$LEASE_BIN" ] && [ -x "$LEASE_BIN" ]; then
    NOTE="llama.cpp 500+500 $(basename "$MODEL") items=${ITEMS}"
    exec env LLAMACPP_CROSSREF_LEASED=1 "$LEASE_BIN" run --cards "$CARDS" --wait "$LEASE_WAIT" \
        --ttl 7200 --note "$NOTE" -- bash "$HERE/llamacpp_crossref.sh" "$@"
  else
    echo "gpu-lease: not installed ('gpu-lease' not found${LEASE_BIN:+ at $LEASE_BIN}) —" \
         "skipping the card lease and running without one" >&2
  fi
fi

exec "$PYTHON" "$HERE/llamacpp_crossref.py" "${ARGS[@]}"
