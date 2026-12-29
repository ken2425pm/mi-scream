#!/bin/bash
# Build engine/tools/c3_moe_grouped_bench.hip — the grouped MoE expert prompt GEMM (C3-9 item 3, FNX_C3=1).
#   bash engine/tools/build-c3-moe-grouped-bench.sh [outdir]
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); E=$R/engine; H=$R/hip-gfx900
B=${BUILD:-$R/build-gfx900-c3}; OUT=${1:-$B/c3-moe-grouped-bench}
G=${GGML_DIR:-$R/third_party/llama.cpp/ggml}
if [ ! -d "$B/strata-inc" ]; then
  mkdir -p "$B/strata-inc"
  cp -r "$R/third_party/strata/include" "$B/strata-inc/"
  patch -s -p1 -d "$B/strata-inc" < "$H/strata-intrinsics-wave64.patch"
fi
mkdir -p "$OUT"
/opt/rocm/bin/hipcc -x hip --offload-arch=gfx900 -std=c++17 -O3 \
  -I$B/strata-inc/include/strata/hip_compat -I$B/strata-inc/include -I$H/shim -I$E/src/hip -I$E/src \
  -I$E/tools -I$G/src/ggml-cuda -I$G/src -I$G/include \
  -DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 -DFNX_Q35=0 -DFNX_C3=1 -DFNX_HOSTRING=1 -DFNX_HIP=1 -DGGML_USE_HIP=1 \
  -DHIPBLAS_V2=1 -DFNX_PF_JOB=96 -DFNX_DIR=\"$E\" \
  -include $E/p100_compat.h -include $E/src/hip/fnx_hip.h -include $H/shim/fnx_gfx900.h -Wno-unused-result \
  "$E/tools/c3_moe_grouped_bench.hip" -o "$OUT/c3_moe_grouped_bench"
echo "built: $OUT/c3_moe_grouped_bench"
echo "run:   $OUT/c3_moe_grouped_bench ref/c3_moe_weights.bin [iters]"
