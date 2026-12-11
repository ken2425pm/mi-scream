#!/bin/bash
# perf.sh — generation (G7) and prefill throughput for one cell. See perf.py.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
exec "${BENCH_PYTHON:-python3}" "$HERE/perf.py" "$@"
