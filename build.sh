#!/bin/bash
# Build Scream's split engine (mi-scream) for AMD gfx900 (Radeon Instinct MI25 / Vega 10), TheRock ROCm 10.3 (or any ROCm 7.x).
#   Q35=1 bash build.sh    # Qwen4-35B-A3B's engine (build-gfx900-q35/); default: Flash-Next
#   C3=1 bash build.sh     # Nemotron Cascade 3 30B-A3B (nemotron_h_moe, FNX_C3) (build-gfx900-c3/)
# Run inside a ROCm dev container (see hip-gfx900/README-gfx900.md). The Strata and llama.cpp headers are vendored in
# third_party/; override with STRATA=/path/to/strata and GGML_DIR=/path/to/llama.cpp/ggml if you have your own.
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd); E=$R/engine; H=$R/hip-gfx900; JOBS=${JOBS:-6}
Q35=${Q35:-0}   # 0: Flash-Next (default), 1: Qwen4-35B-A3B. One geometry a binary (engine/src/model.hpp)
C3=${C3:-0}     # 1: Nemotron Cascade 3 30B-A3B (nemotron_h_moe), FNX_C3; with Q35=0
case $Q35 in 0|1) ;; *) echo "build.sh: Q35=$Q35: 0 (Flash-Next) or 1 (Qwen4-35B-A3B)" >&2; exit 1 ;; esac
case $C3 in 0|1) ;; *) echo "build.sh: C3=$C3: 0 or 1" >&2; exit 1 ;; esac
if [ "$C3" = 1 ] && [ "$Q35" = 1 ]; then echo "build.sh: C3=1 with Q35=1: one model a build" >&2; exit 1; fi
if [ "$C3" = 1 ]; then B=${BUILD:-$R/build-gfx900-c3}; elif [ "$Q35" = 1 ]; then B=${BUILD:-$R/build-gfx900-q35}; else B=${BUILD:-$R/build-gfx900}; fi
if [ "$C3" = 1 ]; then
  # The c3 engine target (kernels.cu, prefill.cu, p100_moe.cu) is the C3-5..10 work: C3=1 builds the host-only loader
  # check (nemotron_h_moe validation + the placement plan + the Q5_0 -> Q5_1 repack test; src/c3_load.cpp) with g++,
  # no GPU. The engine build below already carries -DFNX_C3=$C3 for when the kernel cards land.
  mkdir -p "$B"
  g++ -std=c++17 -O1 -DFNX_NCARD=2 -DFNX_27B=0 -DFNX_Q35=0 -DFNX_C3=1 -I"$E/src" "$E/tools/c3_load_check.cpp" "$E/src/c3_load.cpp" "$E/src/gguf.cpp" -o "$B/c3_load_check"
  echo "built: $B/c3_load_check (FNX_C3=1, host loader check; the engine target is the C3-5..10 work)"
  exit 0
fi
STRATA=${STRATA:-$R/third_party/strata}   # Strata's HIP shim headers (vendored)
PIN=3cf03257f219afbe7334045ff7c6a06ac68c627d   # the llama.cpp commit the vendored ggml-cuda headers came from
mkdir -p "$B"/obj "$B"/logs "$B"/tu
G=${GGML_DIR:-$R/third_party/llama.cpp/ggml}
[ -f "$G/src/ggml-cuda/vecdotq.cuh" ] || { echo "build.sh: $G is missing; set GGML_DIR to a llama.cpp checkout" >&2; exit 1; }
rm -rf "$B/strata-inc"; mkdir -p "$B/strata-inc"; cp -r "$STRATA/include" "$B/strata-inc/"
patch -s -p1 -d "$B/strata-inc" < "$H/strata-intrinsics-wave64.patch"     # wave64: ballot_sync gives each 32-lane half its own bits
for p in 0 1 2 3 4 5 6 7 8; do printf '#define FNX_KPART %s\n#include "%s/src/kernels.cu"\n' $p "$E" > "$B/tu/kernels_p$p.cu"; done
export FLAGS="-x hip --offload-arch=gfx900 -std=c++17 -O3 -c -I$B/strata-inc/include/strata/hip_compat -I$B/strata-inc/include -I$H/shim -I$E/src/hip -I$E/src -I$E/tools -I$G/src/ggml-cuda -I$G/src -I$G/include -DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 -DFNX_Q35=$Q35 -DFNX_C3=$C3 -DFNX_HOSTRING=1 -DFNX_HIP=1 -DGGML_USE_HIP=1 -DHIPBLAS_V2=1 -DFNX_PF_JOB=96 -DFNX_DIR=\"$E\" -include $E/p100_compat.h -include $E/src/hip/fnx_hip.h -include $H/shim/fnx_gfx900.h -Wno-unused-result ${Q8S_DEFS:-}"
export B
echo $E/src/{moe_mma,p100_moe,engine,engine_common,dflash2,prefill,selftest}.cu $B/tu/*.cu $E/src/{gguf,model,c3_load,store,elastic,session,batch}.cpp $E/tools/sfnx.cpp | tr ' ' '\n' | \
  xargs -P $JOBS -I{} sh -c 'n=$(basename {}); /opt/rocm/bin/hipcc $FLAGS {} -o $B/obj/$n.o > $B/logs/$n.log 2>&1 && echo "  OK   $n" || { echo "  FAIL $n (see $B/logs/$n.log)"; exit 255; }'
/opt/rocm/llvm/bin/clang++ -std=c++17 -O3 -c $E/src/cpu_experts.cpp -o $B/obj/cpu_experts.cpp.o -I$B/strata-inc/include/strata/hip_compat -I$B/strata-inc/include -I$E/src/hip -I$E/src -I$E/tools -I$G/src -I$G/include -I/opt/rocm/include -D__HIP_PLATFORM_AMD__=1 -DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 -DFNX_Q35=$Q35 -DFNX_C3=$C3 -DFNX_HOSTRING=1 -DFNX_HIP=1 -DGGML_USE_HIP=1 -DFNX_DIR=\"$E\"
/opt/rocm/bin/hipcc --offload-arch=gfx900 $B/obj/*.o -L/opt/rocm/lib -lhipblas -lrocblas -lamdhip64 -lpthread -ldl -o $B/mi-scream
echo "built: $B/mi-scream (FNX_Q35=$Q35)"
sha256sum "$B/mi-scream"
