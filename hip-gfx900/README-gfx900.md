# MI-Scream on AMD gfx900 (Radeon Instinct MI-25)

The gfx900 (Vega 10) port of Scream's two-card split engine: every layer split across two MI-25 cards, the experts
resident in HBM, the cards' sums meeting in pinned host memory. It runs Qwen4-35B-A3B and Qwen3.8 Flash-Next 177B.
This page is the port's design notes; the build, the numbers and the run are in the [README](../README.md) and the
[GUIDE](../docs/GUIDE.md).

## What the port changes

- **wave64**: Strata's HIP `ballot_sync` gives each 32-lane half its own bits (`strata-intrinsics-wave64.patch`);
  `__match_any_sync` is emulated per 32-lane half (`shim/fnx_gfx900.h`). Without these: "ring error 2" (NaN).
- **PTX-only spots** (under `FNX_HIP`): L2 prefetch skipped (`hc.cuh`), `%globaltimer` -> `wall_clock64()`
  (`moe.cuh`, `engine.cu`), `prmt` emulated (`dense.cuh`).
- `model.cpp` accepts gfx900 for `FNX_ARCH < 70`; `selftest.cu` skips the tensor-core tests there.
- `engine.cu`: the prompt profiler converts `wall_clock64()` ticks with the device's wall-clock rate.
- `prefill.cu` (HIP only): the prompt path's expert stage is copied by GPU kernels instead of the copy engine (a
  copy-engine copy that waits on another stream's event crawls on gfx900; this took prefill from 37 s to 8.4 s).
  `FNX_STAGE_COPY` (`batch N [U]`, `kernel N`, `kick`, `sdma`) and `FNX_STAGE_COPY_FILE` tune it.

## Build

The build uses the vendored headers (`third_party/strata`, `third_party/llama.cpp`), so no external checkout and no
network are needed:

```sh
Q35=1 bash hip-gfx900/build-gfx900.sh     # Qwen4-35B-A3B
# -> build-gfx900-q35/mi-scream
```

TheRock ROCm 10.3 is the build this lane uses; a ROCm 7.x dev container also works (on 7.x, gfx900 rocBLAS kernels
may need copying from a 6.3.x install). See the [GUIDE](../docs/GUIDE.md) for the model files, the run, and the
host settings.

## Host settings that matter

- Kernel command line `intel_iommu=on iommu=pt pcie_aspm=off`: RAM -> card copies went 1.25 -> 3.4 GB/s.
- `ulimit -c 0` before starting: a crash of the ~44 GB engine process otherwise writes a core file that size.

## Profile notes (2x 16 GB cards, 64 GB RAM)

`FNX_EXPERT_RAM_GIB 29`, `FNX_EXPERT_DYN_GIB 9`, `FNX_PF_STAGE_MIB 384` with `FNX_PF_TAIL_MIB 1500` (the stage lives
in slots lent while reading), `FNX_PF_ROWS 4096`, `FNX_PF_DMA 0`, `FNX_PEER 0`, `FNX_CLOCK_K 3`,
`FNX_PREFETCH_WANT 2` / `FNX_PREFETCH_MIN_T 2`, `FNX_MTP_NORM_STREAMS 1`, `FNX_QSA_STAGE 1`.

## Not working on gfx900 (yet)

- `FNX_P100_DMA=1` (copy-engine miss path while writing): warm-up hangs, then "window: a ring sum timed out".
- `GPU_MAX_HW_QUEUES=16`: HSA out of resources at start.
- `rocprofv3` kernel tracing deadlocks the prompt path's ring.
- No P2P: this is the `FNX_HOSTRING` build; the cards trade sums through page-locked host memory.

## Credits

Scream-P100 (Megla123), Strata (Niko1221 and the Strata contributors), and the gfx900 port (bicktwister), MIT. See
[CREDITS.md](../CREDITS.md) and [LINEAGE.md](../LINEAGE.md).
