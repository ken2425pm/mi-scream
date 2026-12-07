#!/bin/bash
# run_bf16.sh — the top rung: BF16 (112 GB), the near-original reference.
# Waits for the Q8 run, then captures a small sample (BF16 is mostly on CPU).
#
# Environment (all optional; the defaults are repo-relative, so a fresh clone runs):
#   BASE           repo root                          (default: the parent of this tests/ dir)
#   TESTS          data dir: datasets, regression.py  (default: $BASE/tests)
#   WORK           output dir: answers + logs         (default: $TESTS)
#   MODEL_BF16     the BF16 GGUF the oracle loads     (default: $BASE/models/Qwen4-35B-A3B-BF16.gguf)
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
MODEL_BF16=${MODEL_BF16:-$BASE/models/Qwen4-35B-A3B-BF16.gguf}
LLAMA_SERVER=${LLAMA_SERVER:-llama-server}
export BASE TESTS WORK
mkdir -p "$B"
LOG=$B/run_bf16.log
exec >> "$LOG" 2>&1
echo "=== BF16 WAIT $(date -Is) ==="

for i in $(seq 1 240); do
  if grep -q "Q8 DONE" $B/run_q8.log 2>/dev/null; then echo "q8 done"; break; fi
  if ! pgrep -f "run_q8.sh" >/dev/null; then echo "q8 process gone"; break; fi
  sleep 60
done

echo "=== BF16 START $(date -Is) ==="
systemctl --user stop scream-oracle 2>/dev/null; sleep 5
systemctl --user reset-failed scream-oracle 2>/dev/null
# 112 GB model: 10 layers on VRAM, the rest on CPU; -c 8192 keeps the KV small.
systemd-run --user --collect -p MemoryMax=180G --unit=scream-oracle -- bash -c "numactl --cpunodebind=0 --localalloc $LLAMA_SERVER -c 8192 -ngl 10 -m $MODEL_BF16 --load-mode mlock -ot per_layer_token_embd=CPU --top-p 0.95 --top-k 20 --min-p 0.0 -np 1 -t 12 --numa numactl -s 0 --temp 0 --host 127.0.0.1 --port 8099"
for i in $(seq 1 180); do curl -s --max-time 2 http://127.0.0.1:8099/health 2>/dev/null | grep -q '"ok"' && { echo "bf16 ready"; break; }; sleep 5; done

$V $R capture-oracle gsm8k 8099 $B/answers_gsm8k_bf16.json 10
$V $R capture-oracle mmlu 8099 $B/answers_mmlu_bf16.json 100
systemctl --user stop scream-oracle 2>/dev/null; sleep 8

echo "=== BF16 accuracy vs dataset key ==="
$V $R score gsm8k $B/answers_gsm8k_bf16.json
$V $R score mmlu $B/answers_mmlu_bf16.json
echo "=== BF16 vs Q8_0 (same engine) ==="
$V $R compare gsm8k $B/answers_gsm8k_q8.json $B/answers_gsm8k_bf16.json
$V $R compare mmlu $B/answers_mmlu_q8.json $B/answers_mmlu_bf16.json
echo "=== BF16 vs Q4 (same engine) ==="
$V $R compare gsm8k $B/answers_gsm8k_oracle.json $B/answers_gsm8k_bf16.json
$V $R compare mmlu $B/answers_mmlu_oracle.json $B/answers_mmlu_bf16.json
echo "=== BF16 DONE $(date -Is) ==="
