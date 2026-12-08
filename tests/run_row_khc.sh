#!/bin/bash
# run_row_khc.sh — the row-optimized k_hc (parked 8200820e build) on the full 500+500,
# at Q4_K_XL and Q8_0. Scores answer-level accuracy vs the key and measures agreement
# with the pre-merge (shipped a26e6e37) engine and with llama.
#
# Environment (all optional; the defaults are repo-relative, so a fresh clone runs):
#   BASE           repo root                          (default: the parent of this tests/ dir)
#   TESTS          data dir: datasets, regression.py  (default: $BASE/tests)
#   WORK           output dir: answers + logs         (default: $TESTS)
#   ENGINE_Q4      engine binary/launcher, Q4 stage   (default: $ENGINE)
#   ENGINE_ARGS_Q4 argv for the Q4 stage              (default: --native "$MODEL")
#   ENGINE_Q8      engine binary/launcher, Q8 stage   (default: $ENGINE)
#   ENGINE_ARGS_Q8 argv for the Q8 stage              (default: --native "$MODEL_Q8")
#   MODEL          the Q4 GGUF  (default: $BASE/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf)
#   MODEL_Q8       the Q8_0 GGUF (default: $BASE/models/Qwen4-35B-A3B-Q8_0.gguf)
#   PYTHON         python for regression.py score/compare (default: python3)
#   PYTHON_TOK     python with `tokenizers` for parse-scream (default: $PYTHON)
#   LLAMA_TOKENIZE llama.cpp tokeniser                 (default: llama-tokenize on PATH)
#
# The row-split binaries differ from the shipped build (ENGINE); point ENGINE_Q4/ENGINE_Q8 at them.
# Assumes Linux with `systemd --user` (the engine runs as a transient unit) and `numactl`.
set -u
BASE=${BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
TESTS=${TESTS:-$BASE/tests}
WORK=${WORK:-$TESTS}
R=$TESTS/regression.py
B=$WORK
V=${PYTHON:-python3}
S=${PYTHON_TOK:-${PYTHON:-python3}}
ENGINE=${ENGINE:-$BASE/build-gfx900-q35/mi-scream}
MODEL=${MODEL:-$BASE/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf}
MODEL_Q8=${MODEL_Q8:-$BASE/models/Qwen4-35B-A3B-Q8_0.gguf}
ENGINE_Q4=${ENGINE_Q4:-$ENGINE}
ENGINE_Q8=${ENGINE_Q8:-$ENGINE}
if [ -z "${ENGINE_ARGS_Q4:-}" ]; then ENGINE_ARGS_Q4="--serve --native $MODEL"; fi
if [ -z "${ENGINE_ARGS_Q8:-}" ]; then ENGINE_ARGS_Q8="--serve --native $MODEL_Q8"; fi
LLAMA_TOKENIZE=${LLAMA_TOKENIZE:-llama-tokenize}
export BASE TESTS WORK MODEL LLAMA_TOKENIZE
mkdir -p "$B"
LOG=$B/run_row_khc.log
exec >> "$LOG" 2>&1
echo "=== ROW START $(date -Is) ==="
systemctl --user stop scream-oracle 2>/dev/null; sleep 3

run_stage() {
  local eng=$1 args=$2 prog=$3 gen=$4 tag=$5
  systemctl --user reset-failed scream-a 2>/dev/null
  systemd-run --user --collect --wait -p MemoryMax=140G --unit=scream-a -- bash -c "cd $BASE && $eng $args < $B/$gen > $B/answers_${tag}.engine 2>&1"
  echo "$tag runner=$eng rc=$? DONE=$(grep -c '^DONE' $B/answers_${tag}.engine)"
  $S $R parse-scream $prog $B/answers_${tag}.engine $B/answers_${tag}.json
  $V $R score $prog $B/answers_${tag}.json
}

echo "--- Q4_K_XL row-split ---"
run_stage "$ENGINE_Q4" "$ENGINE_ARGS_Q4" gsm8k gsm8k.gen rowq4_g8
run_stage "$ENGINE_Q4" "$ENGINE_ARGS_Q4" mmlu  mmlu.gen  rowq4_mm
echo "--- Q8_0 row-split ---"
run_stage "$ENGINE_Q8" "$ENGINE_ARGS_Q8" gsm8k gsm8k.gen rowq8_g8
run_stage "$ENGINE_Q8" "$ENGINE_ARGS_Q8" mmlu  mmlu.gen  rowq8_mm

echo "=== row Q4 vs pre-merge Q4 / llama Q4 ==="
$V $R compare gsm8k $B/answers_gsm8k_scream.json $B/answers_rowq4_g8.json
$V $R compare mmlu  $B/answers_mmlu_scream.json  $B/answers_rowq4_mm.json
$V $R compare gsm8k $B/answers_gsm8k_oracle.json $B/answers_rowq4_g8.json
$V $R compare mmlu  $B/answers_mmlu_oracle.json  $B/answers_rowq4_mm.json
echo "=== row Q8 vs pre-merge Q8 / llama Q8 ==="
$V $R compare gsm8k $B/answers_gsm8k_screamq8.json $B/answers_rowq8_g8.json
$V $R compare mmlu  $B/answers_mmlu_screamq8.json  $B/answers_rowq8_mm.json
$V $R compare gsm8k $B/answers_gsm8k_q8_full.json $B/answers_rowq8_g8.json
$V $R compare mmlu  $B/answers_mmlu_q8_full.json  $B/answers_rowq8_mm.json
echo "=== ROW DONE $(date -Is) ==="
