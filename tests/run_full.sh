#!/bin/bash
# run_full.sh — the full 1000-item regression run (GSM8K 500 + MMLU 500).
# Gate: Scream vs the DATASET key.  Measurement: Scream vs llama.cpp (acceptability).
#
# Environment (all optional; the defaults are repo-relative, so a fresh clone runs):
#   BASE           repo root                          (default: the parent of this tests/ dir)
#   TESTS          data dir: datasets, regression.py  (default: $BASE/tests)
#   WORK           output dir: answers + logs         (default: $TESTS)
#   ENGINE         engine binary or launcher, reads GEN lines on stdin
#                                                     (default: $BASE/build-gfx900-q35/mi-scream)
#   ENGINE_ARGS    engine argv                        (default: --native "$MODEL")
#   MODEL          the GGUF the engine and the oracle load
#                                                     (default: $BASE/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf)
#   PYTHON         python for regression.py capture/score/gen (default: python3)
#   PYTHON_TOK     python with `tokenizers` for parse-scream  (default: $PYTHON)
#   LLAMA_SERVER   llama.cpp oracle server             (default: llama-server on PATH)
#   LLAMA_TOKENIZE llama.cpp tokeniser                 (default: llama-tokenize on PATH)
#
# Assumes Linux with `systemd --user` (the oracle and the engine run as transient units) and `numactl`.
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
if [ -z "${ENGINE_ARGS:-}" ]; then ENGINE_ARGS="--serve --native $MODEL"; fi
LLAMA_SERVER=${LLAMA_SERVER:-llama-server}
LLAMA_TOKENIZE=${LLAMA_TOKENIZE:-llama-tokenize}
export BASE TESTS WORK MODEL LLAMA_TOKENIZE
mkdir -p "$B"
LOG=$B/run_full.log
exec >> "$LOG" 2>&1
echo "=== START $(date -Is) ==="
trap 'systemctl --user stop scream-oracle 2>/dev/null' EXIT

# 1. oracle (same quant as Scream: Q4_K_XL)
systemctl --user stop scream-oracle 2>/dev/null; sleep 3
systemctl --user reset-failed scream-oracle 2>/dev/null
systemd-run --user --collect -p MemoryMax=140G --unit=scream-oracle -- bash -c "numactl --cpunodebind=0 --localalloc $LLAMA_SERVER -c 114688 -sm tensor -ngl all -m $MODEL --load-mode mlock -ot per_layer_token_embd=CPU --top-p 0.95 --top-k 20 --min-p 0.0 -np 1 -t 12 --numa numactl -s 0 --temp 0 --host 127.0.0.1 --port 8099"
for i in $(seq 1 40); do curl -s --max-time 2 http://127.0.0.1:8099/health 2>/dev/null | grep -q '"ok"' && { echo "oracle ready"; break; }; sleep 5; done

# 2. oracle captures
$V $R capture-oracle gsm8k 8099 $B/answers_gsm8k_oracle.json
$V $R capture-oracle mmlu 8099 $B/answers_mmlu_oracle.json

# 3. stop the oracle (free VRAM for Scream)
systemctl --user stop scream-oracle 2>/dev/null; sleep 8

# 4. Scream GEN lines + runs
$V $R gen-scream gsm8k $B/gsm8k.gen
$V $R gen-scream mmlu $B/mmlu.gen
systemctl --user reset-failed scream-full1 2>/dev/null
systemd-run --user --collect --wait -p MemoryMax=140G --unit=scream-full1 -- bash -c "cd $BASE && $ENGINE $ENGINE_ARGS < $B/gsm8k.gen > $B/gsm8k.engine 2>&1"
echo "gsm8k engine rc=$? DONE=$(grep -c '^DONE' $B/gsm8k.engine)"
systemctl --user reset-failed scream-full2 2>/dev/null
systemd-run --user --collect --wait -p MemoryMax=140G --unit=scream-full2 -- bash -c "cd $BASE && $ENGINE $ENGINE_ARGS < $B/mmlu.gen > $B/mmlu.engine 2>&1"
echo "mmlu engine rc=$? DONE=$(grep -c '^DONE' $B/mmlu.engine)"

# 5. parse
$S $R parse-scream gsm8k $B/gsm8k.engine $B/answers_gsm8k_scream.json
$S $R parse-scream mmlu $B/mmlu.engine $B/answers_mmlu_scream.json

# 6. gate (dataset key) + reference + acceptability
echo "=== accuracy vs dataset key (the gate) ==="
$V $R score gsm8k $B/answers_gsm8k_scream.json
$V $R score mmlu $B/answers_mmlu_scream.json
echo "=== reference: llama.cpp vs dataset key ==="
$V $R score gsm8k $B/answers_gsm8k_oracle.json
$V $R score mmlu $B/answers_mmlu_oracle.json
echo "=== acceptability: Scream vs llama.cpp ==="
$V $R compare gsm8k $B/answers_gsm8k_oracle.json $B/answers_gsm8k_scream.json
$V $R compare mmlu $B/answers_mmlu_oracle.json $B/answers_mmlu_scream.json

# 7. PyTest gate
echo "=== pytest gate ==="
cd $BASE && $V -m pytest -q $TESTS/test_regression.py 2>&1 | tail -15
echo "=== DONE $(date -Is) ==="
