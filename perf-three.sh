#!/bin/bash
# Three-way decode comparison, back to back, same cap, same protocol.
set -uo pipefail
S=/media/ken/data/scratch/mi-scream-q8s
L=$S/perf-three.log
cd /home/ken/mi-scream || exit 2
: > "$L"
for pair in "base:/media/ken/data/scratch/mi-scream-rowsplit-nsp/build-gfx900-q35-armb/mi-scream" \
            "B:$S/build-B/mi-scream" "C:$S/build-C/mi-scream"; do
  tag=${pair%%:*}; bin=${pair#*:}
  echo "=== $tag  $(sha256sum "$bin" | cut -c1-16)" | tee -a "$L"
  ./tools/bench/perf.sh --exe "$bin" --yes 2>&1 | tee -a "$L" | grep -E 'per-prompt mean'
done
echo done >> "$L"
