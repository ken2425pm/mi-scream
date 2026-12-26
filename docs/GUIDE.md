# MI-Scream: the guide

Here is how you run MI-Scream for yourself on two Radeon Instinct MI-25 (gfx900) or MI-50 (gfx906) cards.

## What you need

- **Two cards**: MI-25 16 GB (gfx900, verified), or MI-50 32 GB (gfx906, planned).
- **TheRock ROCm 10.3** (or any ROCm 7.x). The build uses `/opt/rocm/bin/hipcc`.
- **`patch`** (the build applies `hip-gfx900/strata-intrinsics-wave64.patch`) and **`git`** (the clone); the host
  object compiles with `/opt/rocm/llvm/bin/clang++`, which ships with ROCm.
- **64 GB of RAM**: Qwen4-35B-A3B UD-Q4_K_XL holds about 40 GB once loaded.
- **The vendored headers** are in `third_party/` (Strata's HIP shim and the pinned llama.cpp ggml headers); no
  external checkout or network fetch is needed to build.
- **The model**: Unsloth's **Qwen4-35B-A3B UD-Q4_K_XL** (36.2 GB: 24.7 GB of weights and the 11.5 GB lookup
  table; its experts all fit on two MI-25, about 10.2 GB a card). For Flash-Next, Unsloth's UD-Q4_K_XL.

## Build

```sh
Q35=1 bash build.sh
# -> build-gfx900-q35/mi-scream
```

`Q35=1` builds the Qwen4-35B-A3B geometry; drop it for Flash-Next (one geometry per binary,
`engine/src/model.hpp`). The build uses the vendored headers in `third_party/`, so it needs no network. A clean
build takes about 20–25 minutes on PER720 (24 objects; `JOBS=` sets the parallel jobs, default 6).

## Run

First prepare the data directory — the model files, the Strata serve tree (v0.2.9 and its `.venv`) and a profile:

```sh
bash setup.sh DATA --model qwen4_35b
```

`setup.sh` creates the server's Python environment (pip, one download) and writes `DATA/profile.json`; it fetches no
models. Get those separately with `bash download-models.sh --model qwen4_35b --models DIR` (resumable, SHA-256
verified), or point setup at a GGUF you already have: `--model-file /path/to/Qwen4-35B-A3B-UD-Q4_K_XL.gguf`. For
the Qwen4 geometry it expects `build-gfx900-q35/mi-scream`, so build that first (`Q35=1 bash build.sh`). Then drive
the engine through Strata's OpenAI-compatible server:

```sh
bash run.sh DATA            # --port and --host are optional
```

The engine is the profile's `exe`. It runs as `--serve` — the GEN/BGEN line protocol on stdin — which the server
adds; running the binary directly needs the same `--serve`.

Host settings that matter:

- Kernel command line `intel_iommu=on iommu=pt pcie_aspm=off`: RAM → card copies went 1.25 → 3.4 GB/s.
- `ulimit -c 0` before starting: a crash of the ~44 GB engine otherwise writes a core file that size.

## The numbers (2× MI-25 16 GB)

| Model | Measured | Power |
|---|---|---|
| Qwen4-35B-A3B, UD-Q4_K_XL — decode | **92.4 tok/s** | 125 W |
| Qwen4-35B-A3B, UD-Q4_K_XL — 4K filler prefill (legacy) | **1,132 tok/s** | 125 W |
| Qwen4-35B-A3B, UD-Q4_K_XL — 32K prompt (NIAH) | **1,450 tok/s** | 125 W |
| Flash-Next 177B, UD-Q4_K_XL — decode | **31.2 tok/s** | 150 W |
| Flash-Next 177B — prefill, 3.8–4.0 K | **538.7 tok/s** | 150 W |

Every throughput figure carries its power cap; on these cards the two are not separable. The Qwen4 prefill rows
are cold prompts, medians of 3 reps: 4K is `tools/bench/perf.py`'s repeated-filler ladder (the legacy cell) and
32K is `tools/bench/prefill_long.py`'s NIAH prose (32,837 tok), median of 3 counted reps after 1 warm-up on main
`6d99346`. The 125 W NIAH length ladder (one engine load per rung, `--max-context` = L + 2304): 4k 1,255 · 16k
**1,465** · 32k 1,450 · 65k 1,419 · 98k 1,385 · 131k 1,360 · 262k 1,246 · 524k 1,027 tok/s — the peak is at 16k,
and 524k reads ~30 % below it (K/V pool lends 1.88 GiB of expert slots a card there). What must be quoted with a
prefill number — prompt family, cell, n, range, caps, sclk, binary sha256 and git head — is in
[`PREFILL-MEASUREMENT.md`](PREFILL-MEASUREMENT.md). Pre-switch Qwen4 is
57.7 tok/s @ 125 W. The engine's answers diverge from llama.cpp by about a quantization step; the accuracy and
the yardstick are in the [README](../README.md#correctness).

**Standard cells (125 W per card, 512K context depth, `--max-context 526592`)**, main `99ab7bf` / binary
`c7cff286…`, INT8 KV, caps read 125/125 W: 16K prefill read **1,461.8 tok/s** (1,452.4–1,466.6, n=3) and 32K
prefill read **1,447.5 tok/s** (1,429.6–1,449.4, n=3) — NIAH cold prompts, 1 warm-up + 3 counted reps, one engine
load; decode at 512K depth **85.3 tok/s** greedy128 (acc 67.4 %, 3.46 tok/round) and **58.4 tok/s** sampled128
(acc 61.4 %, 1.73 tok/round) from the depth-probe rung 524,288; the 512K read is **1,026.8 tok/s** (1,004.9–1,028.8,
n=3). The 512K-configured reads sit −0.2 % from the `L + 2304` ladder rungs (same binary and cap, different
session — a comparison, not a paired A/B). Table,
state, exact commands and the Scream-P100 cross-machine reference: [`PREFILL-MEASUREMENT.md`](PREFILL-MEASUREMENT.md)
§ *The standard cells*.

## Check it yourself

`tests/` is the harness: the 500-item GSM8K and MMLU keys, the scoring against the dataset key
(`regression.py`), and the scripts that produced the numbers above.

## Known issues on gfx900

- `FNX_P100_DMA=1` (the copy-engine miss path) hangs, then "window: a ring sum timed out".
- `GPU_MAX_HW_QUEUES=16`: HSA out of resources at start.
- `rocprofv3` kernel tracing deadlocks the prompt path's ring.
- No P2P: this is the `FNX_HOSTRING` build; the cards trade sums through page-locked host memory.

## More

- [`../README.md`](../README.md): what MI-Scream is, the measured evidence, the correctness.
- [`scream-qwen4-gfx900.md`](scream-qwen4-gfx900.md): the Qwen4 runbook (the numbers, the kernel work).
- [`gfx900-profiling.md`](gfx900-profiling.md): the profiling (the dispatch share, the `k_hc` harness).
- [`SWITCHES.md`](SWITCHES.md): every `FNX_*` switch.
- [`QWEN4-35B.md`](QWEN4-35B.md): the model, on the P100 reference.
