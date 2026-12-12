#!/bin/bash
# Build engine/tools/q8s_bench.hip — the dense Q8_0 matvec on its own (card t_e9b73357).
# The flags are build.sh's, so the harness compiles the same kernel the lane does —
# including /opt/rocm (10.3, the stack the lane measured on) and Q35=1's geometry.
#   bash engine/tools/build-q8s-bench.sh [outdir]      default outdir: $B/q8s-bench
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); E=$R/engine; H=$R/hip-gfx900
B=${BUILD:-$R/build-gfx900-q35}; OUT=${1:-$B/q8s-bench}
G=${GGML_DIR:-$R/third_party/llama.cpp/ggml}
[ -d "$G/src/ggml-cuda" ] || { echo "need a llama.cpp checkout at $G (set GGML_DIR)" >&2; exit 1; }
[ -d "$B/strata-inc" ] || { echo "need $B/strata-inc (run build.sh once)" >&2; exit 1; }
mkdir -p "$OUT"
/opt/rocm/bin/hipcc -x hip --offload-arch=gfx900 -std=c++17 -O3 \
  -I$B/strata-inc/include/strata/hip_compat -I$B/strata-inc/include -I$H/shim -I$E/src/hip -I$E/src \
  -I$E/tools -I$G/src/ggml-cuda -I$G/src -I$G/include \
  -DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 -DFNX_Q35=1 -DFNX_HOSTRING=1 -DFNX_HIP=1 -DGGML_USE_HIP=1 \
  -DHIPBLAS_V2=1 -DFNX_PF_JOB=96 -DFNX_DIR=\"$E\" \
  -include $E/p100_compat.h -include $E/src/hip/fnx_hip.h -include $H/shim/fnx_gfx900.h -Wno-unused-result \
  "$E/tools/q8s_bench.hip" -o "$OUT/q8s_bench"
echo "built: $OUT/q8s_bench"
echo "run:   $OUT/q8s_bench [rows] [cols] [T] [iters] [twin] [segs]"
