#!/bin/bash
# Measure one build identically: G7 decode at the live cap, then the 40-item stream gate.
#   measure.sh <binary> <tag>
set -uo pipefail
BIN=${1:?binary}
TAG=${2:?tag}
L=/media/ken/data/scratch/mi-scream-q8s/measure-$TAG.log
cd /home/ken/mi-scream || exit 2
{
  echo "=== $TAG  $BIN"
  sha256sum "$BIN"
  ./tools/bench/perf.sh --exe "$BIN" --yes
  ./tools/bench/accuracy.sh --exe "$BIN" --sets gsm8k --items 40 --yes
} > "$L" 2>&1
echo "=== $TAG done ===" >> "$L"
grep -E 'per-prompt mean|gsm8k:|recorded md5' "$L"
