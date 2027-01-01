#!/bin/bash
# Build the Cascade-3 engine (C3-10): engine/tools/c3_serve.cpp + src/c3_engine.cu + src/c3_load.cpp + src/gguf.cpp
# (FNX_C3=1, flags of build.sh). Two cards, no MTP.
#   bash engine/tools/build-c3-serve.sh [outdir]
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); E=$R/engine; H=$R/hip-gfx900
B=${BUILD:-$R/build-gfx900-c3}; OUT=${1:-$B}
G=${GGML_DIR:-$R/third_party/llama.cpp/ggml}
[ -d "$G/src/ggml-cuda" ] || { echo "need a llama.cpp checkout at $G (set GGML_DIR)" >&2; exit 1; }
if [ ! -d "$B/strata-inc" ]; then
  mkdir -p "$B/strata-inc"
  cp -r "$R/third_party/strata/include" "$B/strata-inc/"
  patch -s -p1 -d "$B/strata-inc" < "$H/strata-intrinsics-wave64.patch"
fi
mkdir -p "$OUT/obj-c3serve"
FLAGS="-x hip --offload-arch=gfx900 -std=c++17 -O3 -c \
  -I$B/strata-inc/include/strata/hip_compat -I$B/strata-inc/include -I$H/shim -I$E/src/hip -I$E/src -I$E/tools \
  -I$G/src/ggml-cuda -I$G/src -I$G/include \
  -DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 -DFNX_Q35=0 -DFNX_C3=1 -DFNX_HOSTRING=1 -DFNX_HIP=1 -DGGML_USE_HIP=1 \
  -DHIPBLAS_V2=1 -DFNX_PF_JOB=96 -DFNX_DIR=\"$E\" \
  -include $E/p100_compat.h -include $E/src/hip/fnx_hip.h -include $H/shim/fnx_gfx900.h -Wno-unused-result"
for src in "$E/src/c3_engine.cu" "$E/tools/c3_serve.cpp" "$E/tools/c3_oracle_gate.cpp" "$E/src/c3_load.cpp" "$E/src/gguf.cpp"; do
  n=$(basename "$src"); o="$OUT/obj-c3serve/$n.o"
  /opt/rocm/bin/hipcc $FLAGS "$src" -o "$o" || { echo "FAIL $n"; exit 1; }
done
/opt/rocm/bin/hipcc --offload-arch=gfx900 "$OUT"/obj-c3serve/c3_engine.cu.o "$OUT"/obj-c3serve/c3_serve.cpp.o \
  "$OUT"/obj-c3serve/c3_load.cpp.o "$OUT"/obj-c3serve/gguf.cpp.o -L/opt/rocm/lib -lamdhip64 -lpthread -ldl -o "$OUT/c3_serve"
/opt/rocm/bin/hipcc --offload-arch=gfx900 "$OUT"/obj-c3serve/c3_engine.cu.o "$OUT"/obj-c3serve/c3_oracle_gate.cpp.o \
  "$OUT"/obj-c3serve/c3_load.cpp.o "$OUT"/obj-c3serve/gguf.cpp.o -L/opt/rocm/lib -lamdhip64 -lpthread -ldl -o "$OUT/c3_oracle_gate"
echo "built: $OUT/c3_serve"
echo "run:   $OUT/c3_serve --serve --native MODEL.gguf [--max-context N]"
