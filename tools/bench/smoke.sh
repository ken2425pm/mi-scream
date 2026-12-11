#!/bin/bash
# smoke.sh — is the engine healthy? One load, one greedy answer, optional hc_bench T=1..3.
# See smoke.py for the details. Safe at any power cap.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
exec "${BENCH_PYTHON:-python3}" "$HERE/smoke.py" "$@"
