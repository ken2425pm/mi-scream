#!/bin/bash
# Shipped vs D (R4_T=1 only), back to back, plus the stream gate on D.
set -uo pipefail
S=/media/ken/data/scratch/mi-scream-q8s
L=$S/perf-D.log
cd /home/ken/mi-scream || exit 2
: > "$L"
for pair in "base:/media/ken/data/scratch/mi-scream-rowsplit-nsp/build-gfx900-q35-armb/mi-scream" \
            "D:$S/build-D/mi-scream"; do
  tag=${pair%%:*}; bin=${pair#*:}
  echo "=== $tag $(sha256sum "$bin" | cut -c1-16)" | tee -a "$L"
  ./tools/bench/perf.sh --exe "$bin" --yes 2>&1 | tee -a "$L" | grep -E 'per-prompt mean|tok ->'
done
echo "=== D stream gate ===" | tee -a "$L"
./tools/bench/accuracy.sh --exe "$S/build-D/mi-scream" --sets gsm8k --items 40 --yes 2>&1 \
  | tee -a "$L" | grep -E 'gsm8k:|recorded md5'
echo done >> "$L"
