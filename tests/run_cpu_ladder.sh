#!/bin/bash
# run_cpu_ladder.sh — clean quantization ladder, all on pure CPU (-ngl 0).
# Waits for the Scream-Q8_0 run, then captures MMLU 50 at BF16, Q8, Q6, Q4 and compares them.
#
# Environment (all optional; the defaults are repo-relative, so a fresh clone runs):
#   BASE           repo root                          (default: the parent of this tests/ dir)
#   TESTS          data dir: datasets, regression.py  (default: $BASE/tests)
#   WORK           output dir: answers + logs         (default: $TESTS)
#   MODEL_BF16     BF16 GGUF  (default: $BASE/models/Qwen4-35B-A3B-BF16.gguf)
#   MODEL_Q8       Q8_0 GGUF  (default: $BASE/models/Qwen4-35B-A3B-Q8_0.gguf)
#   MODEL_Q6       Q6_K GGUF  (default: $BASE/models/Qwen4-35B-A3B-UD-Q6_K.gguf)
#   MODEL          Q4 GGUF    (default: $BASE/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf)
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
MODEL_Q8=${MODEL_Q8:-$BASE/models/Qwen4-35B-A3B-Q8_0.gguf}
MODEL_Q6=${MODEL_Q6:-$BASE/models/Qwen4-35B-A3B-UD-Q6_K.gguf}
MODEL=${MODEL:-$BASE/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf}
LLAMA_SERVER=${LLAMA_SERVER:-llama-server}
export BASE TESTS WORK
mkdir -p "$B"
LOG=$B/run_cpu_ladder.log
exec >> "$LOG" 2>&1
echo "=== CPU LADDER WAIT $(date -Is) ==="

for i in $(seq 1 300); do
  if grep -q "SQ8 DONE" $B/run_scream_q8.log 2>/dev/null; then echo "sq8 done"; break; fi
  if ! pgrep -f "run_scream_q8.sh" >/dev/null; then echo "sq8 process gone"; break; fi
  sleep 60
done

for spec in \
  "bf16 $MODEL_BF16" \
  "q8 $MODEL_Q8" \
  "q6 $MODEL_Q6" \
  "q4 $MODEL"; do
  name=${spec%% *}; model=${spec#* }
  echo "=== CPU $name START $(date -Is) ==="
  systemctl --user stop scream-oracle 2>/dev/null; sleep 3
  systemctl --user reset-failed scream-oracle 2>/dev/null
  systemd-run --user --collect -p MemoryMax=180G --unit=scream-oracle -- bash -c "numactl --cpunodebind=0 --localalloc $LLAMA_SERVER -c 4096 -ngl 0 -m $model --load-mode mlock -ot per_layer_token_embd=CPU --top-p 0.95 --top-k 20 --min-p 0.0 -np 1 -t 12 --numa numactl -s 0 --temp 0 --host 127.0.0.1 --port 8099"
  for i in $(seq 1 120); do curl -s --max-time 2 http://127.0.0.1:8099/health 2>/dev/null | grep -q '"ok"' && { echo "$name ready"; break; }; sleep 5; done
  $V $R capture-oracle mmlu 8099 $B/answers_mmlu_cpu_$name.json 50
  systemctl --user stop scream-oracle 2>/dev/null; sleep 8
  $V $R score mmlu $B/answers_mmlu_cpu_$name.json
done

echo "=== (pure CPU, first 50 MMLU) accuracy + divergence ==="
for name in bf16 q8 q6 q4; do
  printf "%-6s " "$name"; $V $R score mmlu $B/answers_mmlu_cpu_$name.json | tail -1
done
echo "--- pairwise vs BF16 ---"
for name in q8 q6 q4; do
  printf "BF16 vs %-4s " "$name"; $V $R compare mmlu $B/answers_mmlu_cpu_bf16.json $B/answers_mmlu_cpu_$name.json | tail -1
done
echo "=== CPU LADDER DONE $(date -Is) ==="
