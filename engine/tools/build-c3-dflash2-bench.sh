#!/bin/bash
# Build engine/tools/c3_dflash2_bench.hip — the Cascade-3 DFlash2 drafter block pass (t_04818eee), flags of build-c3-moe-bench.sh
# plus engine/src/gguf.cpp (the drafter GGUF is read at run time).
#   bash engine/tools/build-c3-dflash2-bench.sh [outdir]
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); E=$R/engine; H=$R/hip-gfx900
B=${BUILD:-$R/build-gfx900-c3}; OUT=${1:-$B/c3-dflash2-bench}
G=${GGML_DIR:-$R/third_party/llama.cpp/ggml}
[ -d "$G/src/ggml-cuda" ] || { echo "need a llama.cpp checkout at $G (set GGML_DIR)" >&2; exit 1; }
mkdir -p "$OUT"
# gguf.cpp is plain C++ (no HIP): compile it to an object on its own
/opt/rocm/bin/hipcc -x c++ -std=c++17 -O3 -c -I$E/src -DFNX_27B=0 -DFNX_NCARD=2 -DFNX_C3=1 "$E/src/gguf.cpp" -o "$OUT/gguf.o"
/opt/rocm/bin/hipcc -x hip --offload-arch=gfx900 -std=c++17 -O3 -c \
  -I$B/strata-inc/include/strata/hip_compat -I$B/strata-inc/include -I$H/shim -I$E/src/hip -I$E/src \
  -I$E/tools -I$G/src/ggml-cuda -I$G/src -I$G/include \
  -DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 -DFNX_Q35=0 -DFNX_C3=1 -DFNX_HOSTRING=1 -DFNX_HIP=1 -DGGML_USE_HIP=1 \
  -DHIPBLAS_V2=1 -DFNX_PF_JOB=96 -DFNX_DIR=\"$E\" \
  -include $E/p100_compat.h -include $E/src/hip/fnx_hip.h -include $H/shim/fnx_gfx900.h -Wno-unused-result \
  "$E/tools/c3_dflash2_bench.hip" -o "$OUT/c3_dflash2_bench.o"
/opt/rocm/bin/hipcc --offload-arch=gfx900 "$OUT/c3_dflash2_bench.o" "$OUT/gguf.o" -o "$OUT/c3_dflash2_bench" -lpthread
echo "built: $OUT/c3_dflash2_bench"
echo "run:   $OUT/c3_dflash2_bench /media/ken/data/llm/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-Q8_0.gguf [iters]"
