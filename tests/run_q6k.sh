#!/bin/bash
# run_q6k.sh — the quantization data point: llama.cpp Q6_K on the same items, same engine.
# Waits for run_full.sh to finish, then captures Q6_K (GSM8K 100, MMLU 500) and reports
# the Q4->Q6 divergence (llama vs llama) and Q6_K accuracy vs the dataset key.
#
# Environment (all optional; the defaults are repo-relative, so a fresh clone runs):
#   BASE           repo root                          (default: the parent of this tests/ dir)
#   TESTS          data dir: datasets, regression.py  (default: $BASE/tests)
#   WORK           output dir: answers + logs         (default: $TESTS)
#   MODEL_Q6       the Q6_K GGUF the oracle loads     (default: $BASE/models/Qwen4-35B-A3B-UD-Q6_K.gguf)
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
MODEL_Q6=${MODEL_Q6:-$BASE/models/Qwen4-35B-A3B-UD-Q6_K.gguf}
LLAMA_SERVER=${LLAMA_SERVER:-llama-server}
export BASE TESTS WORK
mkdir -p "$B"
LOG=$B/run_q6k.log
exec >> "$LOG" 2>&1
echo "=== Q6K WAIT $(date -Is) ==="

# wait for the full run: 'DONE' in its log, or its process to exit, max 4 h
for i in $(seq 1 240); do
  if grep -q "=== DONE" $B/run_full.log 2>/dev/null; then echo "full run done"; break; fi
  if ! pgrep -f "run_full.sh" >/dev/null; then echo "full run process gone"; break; fi
  sleep 60
done

echo "=== Q6K START $(date -Is) ==="
systemctl --user stop scream-oracle 2>/dev/null; sleep 5
systemctl --user reset-failed scream-oracle 2>/dev/null
systemd-run --user --collect -p MemoryMax=140G --unit=scream-oracle -- bash -c "numactl --cpunodebind=0 --localalloc $LLAMA_SERVER -c 114688 -sm tensor -ngl all -m $MODEL_Q6 --load-mode mlock -ot per_layer_token_embd=CPU --top-p 0.95 --top-k 20 --min-p 0.0 -np 1 -t 12 --numa numactl -s 0 --temp 0 --host 127.0.0.1 --port 8099"
for i in $(seq 1 60); do curl -s --max-time 2 http://127.0.0.1:8099/health 2>/dev/null | grep -q '"ok"' && { echo "q6k ready"; break; }; sleep 5; done

$V $R capture-oracle gsm8k 8099 $B/answers_gsm8k_q6k.json 100
$V $R capture-oracle mmlu 8099 $B/answers_mmlu_q6k.json 0
systemctl --user stop scream-oracle 2>/dev/null; sleep 8

echo "=== Q6_K accuracy vs dataset key ==="
$V $R score gsm8k $B/answers_gsm8k_q6k.json
$V $R score mmlu $B/answers_mmlu_q6k.json
echo "=== quantization divergence: llama Q4 vs llama Q6 (same engine) ==="
$V $R compare gsm8k $B/answers_gsm8k_oracle.json $B/answers_gsm8k_q6k.json
$V $R compare mmlu $B/answers_mmlu_oracle.json $B/answers_mmlu_q6k.json
echo "=== Q6K DONE $(date -Is) ==="
