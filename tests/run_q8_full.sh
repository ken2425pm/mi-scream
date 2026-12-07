#!/bin/bash
# run_q8_full.sh — llama.cpp Q8_0 on the full 500+500 test (GPU placement, -ngl 16).
# Matches the full-500 Q4 run so the Q4-vs-Q8 engine/quant points are apples-to-apples.
#
# Environment (all optional; the defaults are repo-relative, so a fresh clone runs):
#   BASE           repo root                          (default: the parent of this tests/ dir)
#   TESTS          data dir: datasets, regression.py  (default: $BASE/tests)
#   WORK           output dir: answers + logs         (default: $TESTS)
#   MODEL_Q8       the Q8_0 GGUF the oracle loads     (default: $BASE/models/Qwen4-35B-A3B-Q8_0.gguf)
#   PYTHON         python for regression.py           (default: python3)
#   LLAMA_SERVER   llama.cpp oracle server             (default: llama-server on PATH)
#
# Assumes Linux with `systemd --user` (the oracle runs as a transient unit) and `numactl`.
set -u
BASE=${BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
TESTS=${TESTS:-$BASE/tests}
WORK=${WORK:-$TESTS}
R=$TESTS/regression.py
B=$WORK
V=${PYTHON:-python3}
MODEL_Q8=${MODEL_Q8:-$BASE/models/Qwen4-35B-A3B-Q8_0.gguf}
LLAMA_SERVER=${LLAMA_SERVER:-llama-server}
export BASE TESTS WORK
mkdir -p "$B"
LOG=$B/run_q8_full.log
exec >> "$LOG" 2>&1
echo "=== Q8FULL START $(date -Is) ==="

systemctl --user stop scream-oracle 2>/dev/null; sleep 3
systemctl --user reset-failed scream-oracle 2>/dev/null
systemd-run --user --collect -p MemoryMax=180G --unit=scream-oracle -- bash -c "numactl --cpunodebind=0 --localalloc $LLAMA_SERVER -c 8192 -ngl 16 -m $MODEL_Q8 --load-mode mlock -ot per_layer_token_embd=CPU --top-p 0.95 --top-k 20 --min-p 0.0 -np 1 -t 12 --numa numactl -s 0 --temp 0 --host 127.0.0.1 --port 8099"
for i in $(seq 1 120); do curl -s --max-time 2 http://127.0.0.1:8099/health 2>/dev/null | grep -q '"ok"' && { echo "q8 ready"; break; }; sleep 5; done

$V $R capture-oracle gsm8k 8099 $B/answers_gsm8k_q8_full.json 0
$V $R capture-oracle mmlu 8099 $B/answers_mmlu_q8_full.json 0
systemctl --user stop scream-oracle 2>/dev/null; sleep 8

echo "=== Q8_0 full accuracy vs dataset key ==="
$V $R score gsm8k $B/answers_gsm8k_q8_full.json
$V $R score mmlu $B/answers_mmlu_q8_full.json
echo "=== Q8_0 full vs Q4 (llama, full 500) ==="
$V $R compare gsm8k $B/answers_gsm8k_oracle.json $B/answers_gsm8k_q8_full.json
$V $R compare mmlu $B/answers_mmlu_oracle.json $B/answers_mmlu_q8_full.json
echo "=== Q8_0 full vs Scream Q8_0 ==="
$V $R compare gsm8k $B/answers_gsm8k_q8_full.json $B/answers_gsm8k_screamq8.json
$V $R compare mmlu $B/answers_mmlu_q8_full.json $B/answers_mmlu_screamq8.json
echo "=== Q8FULL DONE $(date -Is) ==="
