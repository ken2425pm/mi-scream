#!/bin/bash
# run_scream_q8.sh — Scream (pre-merge gfx900) on the Q8_0 model.
# Waits for the BF16 oracle, then captures GSM8K 100 + MMLU 500 on Scream-Q8_0 and compares
# it to llama-Q8_0 (engine divergence at the higher precision) and to the dataset key.
#
# Environment (all optional; the defaults are repo-relative, so a fresh clone runs):
#   BASE           repo root                          (default: the parent of this tests/ dir)
#   TESTS          data dir: datasets, regression.py  (default: $BASE/tests)
#   WORK           output dir: answers + logs         (default: $TESTS)
#   ENGINE         engine binary or launcher, reads GEN lines on stdin
#                                                     (default: $BASE/build-gfx900-q35/mi-scream)
#   ENGINE_ARGS    engine argv                        (default: --native "$MODEL_Q8")
#   MODEL_Q8       the Q8_0 GGUF the engine loads     (default: $BASE/models/Qwen4-35B-A3B-Q8_0.gguf)
#   PYTHON         python for regression.py capture/score/gen (default: python3)
#   PYTHON_TOK     python with `tokenizers` for parse-scream  (default: $PYTHON)
#   LLAMA_TOKENIZE llama.cpp tokeniser                 (default: llama-tokenize on PATH)
#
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
MODEL_Q8=${MODEL_Q8:-$BASE/models/Qwen4-35B-A3B-Q8_0.gguf}
MODEL=${MODEL:-$MODEL_Q8}
if [ -z "${ENGINE_ARGS:-}" ]; then ENGINE_ARGS="--serve --native $MODEL_Q8"; fi
LLAMA_TOKENIZE=${LLAMA_TOKENIZE:-llama-tokenize}
export BASE TESTS WORK MODEL LLAMA_TOKENIZE
mkdir -p "$B"
LOG=$B/run_scream_q8.log
exec >> "$LOG" 2>&1
echo "=== SQ8 WAIT $(date -Is) ==="

for i in $(seq 1 240); do
  if grep -q "BF16 DONE" $B/run_bf16.log 2>/dev/null; then echo "bf16 done"; break; fi
  if ! pgrep -f "run_bf16.sh" >/dev/null; then echo "bf16 process gone"; break; fi
  sleep 60
done

echo "=== SQ8 START $(date -Is) ==="
$V $R gen-scream gsm8k $B/gsm8k_sq8.gen 100
$V $R gen-scream mmlu $B/mmlu_sq8.gen 0

systemctl --user reset-failed scream-sq8 2>/dev/null
systemd-run --user --collect --wait -p MemoryMax=140G --unit=scream-sq8 -- bash -c "cd $BASE && $ENGINE $ENGINE_ARGS < $B/gsm8k_sq8.gen > $B/gsm8k_sq8.engine 2>&1"
echo "gsm8k engine rc=$? DONE=$(grep -c '^DONE' $B/gsm8k_sq8.engine)"
systemctl --user reset-failed scream-sq8b 2>/dev/null
systemd-run --user --collect --wait -p MemoryMax=140G --unit=scream-sq8b -- bash -c "cd $BASE && $ENGINE $ENGINE_ARGS < $B/mmlu_sq8.gen > $B/mmlu_sq8.engine 2>&1"
echo "mmlu engine rc=$? DONE=$(grep -c '^DONE' $B/mmlu_sq8.engine)"

$S $R parse-scream gsm8k $B/gsm8k_sq8.engine $B/answers_gsm8k_screamq8.json 100
$S $R parse-scream mmlu $B/mmlu_sq8.engine $B/answers_mmlu_screamq8.json 0

echo "=== Scream Q8_0 accuracy vs dataset key ==="
$V $R score gsm8k $B/answers_gsm8k_screamq8.json
$V $R score mmlu $B/answers_mmlu_screamq8.json
echo "=== engine divergence at Q8_0: Scream Q8_0 vs llama Q8_0 ==="
$V $R compare gsm8k $B/answers_gsm8k_q8.json $B/answers_gsm8k_screamq8.json
$V $R compare mmlu $B/answers_mmlu_q8.json $B/answers_mmlu_screamq8.json
echo "=== SQ8 DONE $(date -Is) ==="
