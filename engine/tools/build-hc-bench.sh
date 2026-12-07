#!/bin/bash
# Build engine/tools/hc_bench.hip — k_hc on its own (see docs/gfx900-profiling.md §9).
# The flags are hip-gfx900/build-gfx900.sh's, so the harness compiles the same kernel the lane does.
#   bash engine/tools/build-hc-bench.sh [outdir]      default outdir: $B/hc-bench
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); E=$R/engine; H=$R/hip-gfx900
B=${BUILD:-$R/build-gfx900-q35}; OUT=${1:-$B/hc-bench}
G=${GGML_DIR:-$R/third_party/llama.cpp/ggml}
[ -d "$G/src/ggml-cuda" ] || { echo "need a llama.cpp checkout at $G (set GGML_DIR)" >&2; exit 1; }
[ -d "$B/strata-inc" ] || { echo "need $B/strata-inc (run hip-gfx900/build-gfx900.sh once)" >&2; exit 1; }
mkdir -p "$OUT"
/opt/rocm/bin/hipcc -x hip --offload-arch=gfx900 -std=c++17 -O3 \
  -I$B/strata-inc/include/strata/hip_compat -I$B/strata-inc/include -I$H/shim -I$E/src/hip -I$E/src \
  -I$E/tools -I$G/src/ggml-cuda -I$G/src -I$G/include \
  -DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 -DFNX_Q35=1 -DFNX_HOSTRING=1 -DFNX_HIP=1 -DGGML_USE_HIP=1 \
  -DHIPBLAS_V2=1 -DFNX_PF_JOB=96 -DFNX_DIR=\"$E\" \
  -include $E/p100_compat.h -include $E/src/hip/fnx_hip.h -include $H/shim/fnx_gfx900.h -Wno-unused-result \
  "$E/tools/hc_bench.hip" -o "$OUT/hc_bench"
echo "built: $OUT/hc_bench"
echo "run:   $OUT/hc_bench [T] [iters]     (T = window rows, 1..16; default 3)"
