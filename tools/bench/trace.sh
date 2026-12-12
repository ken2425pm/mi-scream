#!/bin/bash
# trace.sh — kernel time by family for one cell. See trace.py.
#
# Needs a PROFILING build (one with the FNX_EXIT_CLEAN gate); the shipped binary exits through
# std::_Exit and the profiler then writes nothing. Keep this out of a 4 GB memory cgroup: the
# engine dies mid-load. It puts the ROCm bin dir on PATH for rocprofv3.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROCM=${ROCM:-/media/ken/data/rocm-stacks/therock-10.3.0}
export PATH="$ROCM/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM/lib:${LD_LIBRARY_PATH:-}"
exec "${BENCH_PYTHON:-python3}" "$HERE/trace.py" "$@"
