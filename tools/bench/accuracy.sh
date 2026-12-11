#!/bin/bash
# accuracy.sh — the 500-item sets: score against the dataset key plus the stream md5. See accuracy.py.
# Needs an interpreter with the `tokenizers` package (tests/regression.py decodes answers with it);
# it picks the first one that imports, or honours BENCH_PYTHON.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${BENCH_PYTHON:-}
if [ -z "$PY" ]; then
  for c in /home/ken/strata/.venv/bin/python \
           /media/ken/data/scratch/hc-bench-row-split/eval-venv/bin/python \
           python3; do
    "$c" -c 'import tokenizers' >/dev/null 2>&1 && { PY=$c; break; }
  done
fi
if [ -z "$PY" ]; then
  echo "INSTRUMENT FAILED: no python with 'tokenizers' found; set BENCH_PYTHON=<interpreter>" >&2
  exit 2
fi
exec "$PY" "$HERE/accuracy.py" "$@"
