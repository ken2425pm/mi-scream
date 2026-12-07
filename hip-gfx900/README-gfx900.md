# MI-Scream on AMD gfx900 (Radeon Instinct MI25)

> **MI-Scream** builds and runs on **TheRock ROCm 10.3** (PER720). The ROCm 7.2.4 references in the
> test-machine and build sections below are bicktwister's original gfx900 machine; the code is the same.

This branch ports Scream's two-card split engine (`mi-scream`, Qwen3.8 Flash-Next 177B) to AMD Vega 10 / gfx900
through HIP. **Experimental**: tested on one machine. Upstream (P100/CUDA) builds compile exactly as before:
every behaviour change is under `FNX_HIP`.

## Results

2x MI25 16 GB (one on a CPU slot, one behind the chipset via an NVMe-OCuLink adapter, both PCIe 3.0 x4),
i5-8600T, 64 GB RAM, ROCm 7.2.4, Flash-Next IQ3_S, 4,096 context, 120 W per card.

| | 2x MI25 (this branch) | 2x P100 (Scream) |
|---|---|---|
| Writing | 26-27 tok/s | 32.0 tok/s |
| Prefill, 3,105-token prompt | ~368 tok/s (8.4-8.5 s) | ~398 tok/s (7.8 s) |

llama.cpp (ROCm) on the same cards: 5.0 tok/s writing. Correctness: the temp-0 answer matches the P100 engine's,
and a 150-note needle test over the full prompt path passes.

## What changed

- **wave64**: Strata's HIP `ballot_sync` gives each 32-lane half its own bits (`strata-intrinsics-wave64.patch`);
  `__match_any_sync` is emulated per 32-lane half (`shim/fnx_gfx900.h`). Without these: "ring error 2" (NaN).
- **PTX-only spots** (under `FNX_HIP`): L2 prefetch skipped (`hc.cuh`), `%globaltimer` -> `wall_clock64()`
  (`moe.cuh`, `engine.cu`), `prmt` emulated (`dense.cuh`).
- `model.cpp` accepts gfx900 for `FNX_ARCH < 70`; `selftest.cu` skips the tensor-core tests there.
- `engine.cu`: the prompt profiler converts `wall_clock64()` ticks with the device's wall-clock rate.
- `prefill.cu` (HIP only): **the prompt path's expert stage is copied by GPU kernels instead of the copy engine.**
  On gfx900 a copy-engine copy that waits on another stream's event crawls (the profiler books it as `sum`);
  this took prefill from 37 s to 8.4 s.
  - `FNX_STAGE_COPY`: `batch N [U]` (default `batch 6`: one launch per layer, N blocks, U reads in flight),
    `kernel N` (one launch per copy), `kick`, `sdma` (upstream behaviour).
  - `FNX_STAGE_COPY_FILE`: a file whose first line overrides it, re-read every 2 s, for tuning without a restart.

## Build

1. TheRock ROCm 10.3 (this project's build), or a ROCm 7.x dev container (e.g. `rocm/dev-ubuntu-22.04:7.2.4-complete`), with `/dev/kfd` and `/dev/dri`.
2. ROCm 7 ships no gfx900 rocBLAS kernels. Copy them from a ROCm 6.3.x install or image:
   `cp /opt/rocm-6.3.4/lib/rocblas/library/*gfx900* /opt/rocm/lib/rocblas/library/`
3. `STRATA=/path/to/strata-v0.2.9 bash hip-gfx900/build-gfx900.sh` -> `build-gfx900/mi-scream`
4. Run through Strata's server with Scream's `run.sh` and a profile like `hip-gfx900/profile-mi25-example.json`
   (set `exe`, `cwd`, the model paths and `api_key`).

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

Scream-P100 (Megla123) and Strata (Niko1221 and the Strata contributors), MIT. gfx900 port by Doodlebob, same license.
