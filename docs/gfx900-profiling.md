---
title: Profiling gfx900: what works on ROCm 10.3, and a decode-only protocol
created: 2026-12-06
updated: 2026-12-06
type: runbook
tags: [gpu, harness, rocm]
sources: []
author: Hestia@per720
confidence: high
---
# Profiling gfx900: what works on ROCm 10.3, and a decode-only protocol

How to find the *inefficient code* rather than the suspicious code. Written for the MI-25 pair
on per720 after the lint pass (gfx900-lint) ranked candidates it could not weigh: a source
scan cannot say which kernel costs bandwidth, and on this stack the usual derived-metrics tool is
refused outright. Everything below was measured on 2026-12-06 against TheRock 10.3 unless marked
otherwise.

Scope note: the target lane is [scream-qwen4-gfx900](scream-qwen4-gfx900.md), where sampled decode is 0.397× the P100's
at the matched 125 W cap — 0.60 of the 0.661 HBM ratio, i.e. ~1.66× sitting in decode kernels.
The method generalises to any HIP engine on this box.

## 1. Capability: what actually runs on gfx900

| tool | path | measured status |
|---|---|---|
| `rocprofv3` 1.5.2 | `$R/bin/rocprofv3` (`R=<ROCm 10.3 root>`) | **works.** Kernel tracing and hardware counters both produce data; `--list-avail` reports **252 counters, 92 of them hardware-class**. |
| `rocprof-sys-run` | `$R/bin/` | runs; writes a `rocpd` sqlite database (`rocprofsys-w-output/<date>/rocpd-<pid>-0.db`). PC-sampling support untested. |
| `rocprof-compute` (ex-omniperf) | `$R/bin/` | **refuses**: `WARNING Detected GPU architecture: gfx900 is currently NOT supported by the profile mode.` Supported list printed: `gfx908, gfx90a, gfx942, gfx950, gfx1150, gfx1151, gfx1152, gfx1153, gfx1201, gfx1250`. |
| `rocprof` (v1), `rocprofv2` | only in `/opt/rocm-6.3.3` | present, wrong stack for a 10.3-linked binary. |

So there is **no roofline, no wavefront-occupancy report, no derived-metrics view** on this card.
What there is, is raw: per-dispatch timings and register/LDS metadata, and named hardware
counters. For a bandwidth-relative decode gap that is enough — the ratios are arithmetic.

`rocprofv3 --attach PID` exists in this version but **cannot be used here**: `/proc/sys/kernel/yama/ptrace_scope`
is `1`, and an attach attempt returns `Calling attach in librocprofiler-sdk-rocattach.so.1 returned
non-zero status 1`. Plan for rocprofv3 as the *parent* of the run, which means a fresh load per
traced run (~70 s for Qwen4-35B-A3B) and no mid-run attachment to somebody else's engine.

## 2. Rules before collecting anything

1. **Same stack as the binary.** `export R=<ROCm 10.3 root>` then
   `PATH=$R/bin:$PATH LD_LIBRARY_PATH=$R/lib:$LD_LIBRARY_PATH`. A 6.3.3 profiler against a 10.3
   engine is the stack-mixing failure gfx900-porting-checklist §1 exists to prevent.
2. **Quote the power cap with every number.** `power1_cap` is reset by a reboot and
   `rocm-smi --setpoweroverdrive 125` does not persist; read it at run start.
3. **One engine at a time.** `pgrep -af 'mi-scream|sfnx'` first — a decode benchmark beside
   another session's loaded engine measures contention, not the engine.
4. **Decode only.** `rocprofv3` deadlocks this engine's prompt path (scream-instinct-port §3).
   Trace a decode window; filter kernels so the file stays small.
5. **Calibrate a counter before quoting it** (§3). One value I collected disagreed with arithmetic
   by 256× and has never reproduced; a single reading is not a measurement.

## 3. Calibrate: a known-answer counter probe (30 s)

Two launches with a known wave count settle whether counters are real and how they are
normalised. Source kept in the gfx900-lint tree, at `probes/waves_probe.hip`:

```cpp
__global__ void w1(float* o) { if (threadIdx.x == 0 && blockIdx.x == 0) o[0] = 1.0f; }
int main() {
    float* o; hipMalloc(&o, 4); hipMemset(o, 0, 4);
    w1<<<1, 64>>>(o);        // 64 threads  = 1 wave on a 64-lane part
    w1<<<64, 1024>>>(o);     // 65536 threads = 1024 waves
    hipDeviceSynchronize();
}
```

```
hipcc --offload-arch=gfx900 probes/waves_probe.hip -o probes/waves_probe
rocprofv3 -d out --pmc SQ_WAVES SQ_WAVES_sum --kernel-include-regex 'w1' -f csv -- ./probes/waves_probe
```

Measured 2026-12-06, both counters identical: `Workgroup_Size=64 → 1.000000`,
`Workgroup_Size=1024 → 1024.000000`. **Reproduced the same day** from this exact command, and again from
inside a `systemd-run --user` unit (the probe is a normal program, so it does finalize and does write
`counter_collection.csv`), which is what makes it a usable control when an engine run produces nothing. Note that the counter block reports `Workgroup_Size` in the
row, so **check that column, not just the value** — an earlier run of mine showed `SQ_WAVES=256`
for a 16,384×256 memset where arithmetic says 65,536 waves, and I could not explain it. Treat any
counter as unverified until a pair like the above passes for its kernel.

## 4. Layer 0 — the engine's own per-stage timing (no profiler, no deadlock risk)

The engine already instruments a decode window, and this is the cheapest way to split the step
before paying for a trace:

- `FNX_PROF=1` — "what a window's steps cost on card 0: time stamps between them, captured with
  the graph and read after the window" (`engine/src/engine_impl.hpp:226`). Sixteen stages are
  enumerated there: `HC, QKVZ, GDN, OUT, SUM, IDX, QKV, ATT, WO, ROUTER, CACHE, GU, DOWN, JOIN,
  HEAD, PLE`.
- `FNX_RR_TIMES` — router timing dump (`engine/src/kernels.hpp:453`, `rr_times_dump`).
- `FNX_DFLASH2_PROF=1` — drafter stages with a sync after each (`engine/src/dflash2.cu:915`).
- `dalloc_report()` — device buffers by call site (`engine/src/engine.hpp:43`).

**Run 2026-12-06 — and the one line it prints describes the load-time warm-up, not the request.** The
engine warms the prompt path at start (`fnx: warm: prompt path (1100 tokens) ...`), and `FNX_PROF` prints
`fnx prof branje: 1100 vrstic, 1448 ms, 1.32 ms/vrstico: hc 206 qkvz 82 ab 152 gdn 110 out 182 qkv 51 idx 6
sel 1 att 45 wo 0 sum 288 router 17 gu 109 down 61 shared 129 draft 11 end 0` — 1,100 *rows* is that warm-up.
Its denominator is therefore not your prompt, and it says nothing about decode; use it to establish the label
order, then get decode from §5. (Stage totals there that line: `sum` 288 and `hc` 206 of 1,448 ms are the two
largest — the cross-card sum through pinned host memory leads the warm-up window.) If one stage owns the gap, the trace in §5 only needs that stage's
kernels.

## 5. Layer 1 — kernel trace: which kernels own the step

```
R=<ROCm 10.3 root>          # e.g. /opt/rocm, or a TheRock prefix
REPO=<this checkout>
MODEL=<model dir>           # the GGUF, the tokenizer folder and gen16.txt live here
OUT=<scratch dir>/prof-kernel-trace
export PATH=$R/bin:$PATH LD_LIBRARY_PATH=$R/lib:$LD_LIBRARY_PATH
rocprofv3 -d $OUT --kernel-trace -f csv -- \
  $REPO/build-gfx900-q35/mi-scream --serve \
    --native $MODEL/Qwen4-35B-A3B-UD-Q4_K_XL.gguf --mtp nextn \
    --draft-vocab $REPO/engine/data/draft_vocab_sl.bin \
    --max-context 32768 --spec 4 --lookup 15 --conversation-cache-mib 4000 --batch 1 \
    < $MODEL/gen16.txt
```

The engine's line protocol is `GEN <max_new> [key=value ...] <ids>` on stdin
(`engine/tools/sfnx.cpp:7`); one-load request driving is what `sfnx-http.py` does (16 completions
in 6.2 s). **The driver question is settled (2026-12-06):** the direct-launch form above works — the
engine exits on stdin EOF after `DONE`, no hang, and rocprofv3 stays its parent for the whole run,
which is what `ptrace_scope=1` requires. A traced run costs one load (~70 s) plus the generation.

### The trap: this engine exits with `std::_Exit(0)`, so the profiler never finalizes

`engine/tools/sfnx.cpp:1206` ends a clean run with `std::_Exit(0)` — deliberately, because freeing the
conversation cache's pinned memory takes minutes and the stdin reader thread keeps the process up. `_Exit`
runs **no atexit handlers and no destructors**, and rocprofv3's CSV writer is exactly that: it opens its
result files in the finalization path. The symptom is precise and easy to misread as a broken stack — the
log stops after `[rocprofv3] tool initialization` and the engine's own lines, with **no
`output generation` and no `tool finalization`**, and the output directory receives only a multi-megabyte
`<pid>-<pid>-kernel_trace.dat` instead of `<pid>_kernel_trace.csv`. A normal program under the same command
prints `Opened result file …csv`, `output generation`, `tool finalization` and writes the CSV. Same
`rocprofv3`, same stack, same flags — the only difference is the exit path.

So on this engine: **`--kernel-trace -f csv` produces no CSV at all**, and `--pmc` produces
`counter_values.dat` instead of `counter_collection.csv`. Two ways out: run the profiler against a build
whose exit path returns from `main` (an opt-in env-gated clean exit is the smallest change, since the
default must keep the fast `_Exit`), or use a tool that writes continuously rather than at finalization.
Note that a counter run replays kernels and is not a timing measurement: the same decode window measured
68.6 tok/s unprofiled and **32.7 tok/s** under `--pmc`, so never quote a rate from a profiled run.

`<pid>_kernel_trace.csv` gives, per dispatch: `Kernel_Name`, `Start_Timestamp`/`End_Timestamp`
(ns), `VGPR_Count`, `SGPR_Count`, `LDS_Block_Size`, `Scratch_Size`, grid and workgroup. Aggregate
by kernel name and subtract the first (load-time) second, which is the trace's own overhead:

```python
import csv, collections
rows = list(csv.DictReader(open(".../<pid>_kernel_trace.csv")))
t = collections.defaultdict(lambda: [0.0, 0, 0, 0])   # ns, n, vgpr, lds
for r in rows:
    k = r["Kernel_Name"].split("(")[0]
    d = int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
    t[k][0] += d; t[k][1] += 1
    t[k][2] = max(t[k][2], int(r["VGPR_Count"])); t[k][3] = max(t[k][3], int(r["LDS_Block_Size"]))
for k, (ns, n, v, l) in sorted(t.items(), key=lambda kv: -kv[1][0])[:20]:
    print(f"{ns/1e6:9.3f} ms {n:6d} calls  VGPR {v:3d}  LDS {l:5d}  {k}")
```

Ignoring the rocclr noise (`__amd_rocclr_*`, `fillBuffer*`, `memcpy`) leaves the engine's own
kernels; the names to expect first are the ones the lint ranks — `k_moe_rows_w`, `k_moe_rows_w2`,
`k_moe_rows_d`, `k_moe_gu*`, `k_attn_*`, `k_gdn_*`, `k_hc`. Add `--kernel-include-regex` once you
know which four matter, so a whole-model run does not produce a 20 MB csv.

## 6. Layer 2 — counters: which mechanism, not just which kernel

Four groups, and what each rules in or out. Counter names are exactly as `--list-avail` prints
them on this card; the `_sum` variants aggregate across instances (SQ, TCC, TA) and are the ones
to use for totals.

| group | counters | decides |
|---|---|---|
| sector efficiency | `TCC_EA_RDREQ_sum`, `TCC_EA_RDREQ_32B_sum`, `TCC_EA_WRREQ_64B_sum` | **is the gap bytes or instructions?** A high 32 B share means rows landing mid-line. |
| coalescing | `TA_FLAT_READ_WAVEFRONTS_sum`, `TA_FLAT_WRITE_WAVEFRONTS_sum` | requests per wavefront; >1 means the wave is not fetching contiguous lines. |
| instruction mix | `SQ_INSTS_VALU_sum`, `SQ_INSTS_VMEM_RD_sum`, `SQ_INSTS_SMEM_sum`, `SQ_WAVES_sum` | instructions per wave — the number to compare against what the same tile would issue on Pascal. |
| stalls / activity | `TCP_TCP_TA_DATA_STALL_CYCLES_sum`, `GRBM_GUI_ACTIVE`, `GRBM_COUNT` | memory-stalled or simply busy; `SQ_BUSY_CYCLES` if listed. |

```
rocprofv3 -d $OUT-pmc --pmc TCC_EA_RDREQ_sum TCC_EA_RDREQ_32B_sum TA_FLAT_READ_WAVEFRONTS_sum \
       SQ_INSTS_VALU_sum SQ_WAVES_sum GRBM_GUI_ACTIVE --kernel-include-regex 'k_moe_rows' -f csv -- <same launch>
```

If the hardware refuses to co-schedule a set, pass a second `--pmc` group (multi-pass) rather than
dropping counters. `--replay-mode kernel --kernel-replay-beta-enabled` collects groups within one
run by replaying each dispatch with a device-memory snapshot between passes — cheaper than
re-running the application, but it replays *live KV state*, so use it on a window whose output you
do not intend to keep.

**The one counter that saves a build cycle.** The lint's leading packing candidate is the Q6_KH
down-row layout: 212 B a row (3.31 lines), so an eight-row staging block is 1,696 B = 26.5 lines
and every second block starts 32 B into a line. If that costs anything, it must show up as a high
`TCC_EA_RDREQ_32B_sum / TCC_EA_RDREQ_sum` on the down-row kernels. If the 32 B share is
negligible, the candidate is dead without touching the loader, the repack or a single A/B.

## 7. Reading the numbers

Worked arithmetic, from the smoke test: a 64 MB vector add (64 MB read ×2 + 64 MB write = 192 MB)
measured 0.61 ms; at 484 GB/s the memory time is 0.40 ms. Ratio 1.5 → not at the line, and the
kernel's 8 VGPRs say occupancy is not the reason either.

For a decode kernel, in order:

0. **Occupancy before any counter.** Compute waves/CU from the measured model
   (mi25-compute-model), not from the API property: `waves_per_block = ceil(threads/64)`,
   `blocks/CU = min(16 — or 32 for single-wave blocks — 32/waves_per_block)`, then capped by
   `65536 / ceil512(LDS)`. A kernel at 4 waves of 32 is latency-starved whatever its counters say,
   and the arithmetic is more direct than any counter. Full-occupancy budgets: **≤32 VGPRs, ≤80
   SGPRs (derived), ≤8 KiB LDS at 256 threads**; `hipcc --resource-usage` supplies the actual
   VGPR/SGPR/LDS for the model. Do **not** compute this from `maxThreadsPerMultiProcessor` — it
   reports 40 waves on a 32-wave part, which makes every such estimate 25 % optimistic.
1. **Time versus bytes.** `bytes_moved / 484 GB/s` (per card) is the floor. A kernel within ~10 %
   of it has nothing left; one at 0.6× of it has exactly the kind of gap the lane-wide 1.66× is
   made of.
2. **`TCC_EA_RDREQ_32B_sum` share** → alignment/packing (the §6 test).
3. **`TA_FLAT_READ_WAVEFRONTS_sum` per dispatch against the wave count** → coalescing.
4. **`SQ_INSTS_VALU_sum / SQ_WAVES_sum`** → instructions per wave; compare with the same tile on
   the source architecture. This is where a 32-lane kernel that issues the same work twice shows up.
5. **`GRBM_GUI_ACTIVE` versus wall time × clock** → how much of the kernel's life the GPU was
   actually busy rather than stalled.

Only step 1 tells you *whether* to optimise; 2–5 tell you *what*.

Two things no counter here shows. **FMA density in the hot loop**: measured, 8 FMAs per
iteration reaches 91.9 % of the clock-limited peak and 64 reaches 98.1 % with no change in register
count — an issue-slot effect, so check the unroll before believing an instruction-mix number that
looks low. The candidates are already listed: gfx900-lint's `UNROLL` block names every device
loop with a short FMA-light body, tagged `serial-acc` (needs more accumulators) or `strided`
(probably memory-bound). What the counters add is which of the two it is — the sector counters for
`strided`, the VALU/wave ratio for `serial-acc`. And **which source line a stall belongs to**: `rocprof-sys-run` advertises PC sampling but
it is untested on gfx900; until it is, the mapping from counter to line is by kernel, not by line.

 Neither replaces the A/B: the
profiler names the mechanism, the A/B confirms the win and its size.

## 8. Worked example — Qwen4-35B-A3B's decode window (2026-12-06)

The workaround first: a build of the engine that honours **`SFNX_CLEAN_EXIT=1`** (calls `std::exit(0)` in
place of `std::_Exit(0)` at `sfnx.cpp:1206`) lets rocprofv3 finalize, and the CSV appears. It is built as a
*separate* binary (`mi-scream-prof`) so the measured one stays untouched. Kernel tracing is then cheap:
**70.1 tok/s traced against 68.6 unprofiled** — only the counter replays distort time. Whatever else changes,
the trace must be windowed, because the engine runs a **1,100-token prompt warm-up at load**: aggregating the
whole trace mixes that pass in (103,082 dispatches) and hides the decode picture. Keep the last ~1.4 s.

### The current ranking (re-measured after the hc revert)

Numbers below are the build now in the lane: `hc.cuh` at `e16647b`, `FNX_ROWS_W=1 WRB=16
FNX_FOLD_ALL=1`, sampled decode, 41 rounds in 1.184 s, traced at **81.1 tok/s against 79.3
unprofiled** — kernel tracing is cheap enough to trust. Window: the last 1.20 s; dispatch time summed
across both cards is 2,368 ms, i.e. ~2× wall.

| family | ms | share | calls | what it is |
|---|---:|---:|---:|---|
| `k_hc` (variants 3, 4) | 714.7 | **30.2 %** | 7,154 | hyper-connections |
| `k_q8s` + `k_q8s_ab` | 702.8 | **29.7 %** | 14,692 | Q8_0 dense matvecs (LDS 0) |
| `k_moe_rows_w` + `_d` | 274.7 | **11.6 %** | 6,924 | expert rows (`FNX_ROWS_W`) |
| `k_ring` | 163.0 | 6.9 % | 6,924 | cross-card sum through pinned host |
| `k_router_route` | 120.6 | 5.1 % | 3,462 | top-8 selection |
| `k_gdn_core` | 90.1 | 3.8 % | 2,484 | recurrent step |
| rest | ~280 | 11.8 % | — | topk_rows, idx_proj, att_merge, swiglu |
| attention | 9.5 | 0.4 % | — | negligible at this context |

**The ranking moved with the build, and the reason matters.** On the merged-hc build the same measurement
gave `k_hc` **43 %** and the expert rows **1.5 %** — with the heavier hc kernel the run also looped (15
rounds instead of 41), which inflated every per-round cost and deflated the once-a-round kernels. A share
is only valid for the binary and protocol it was taken on.

**The three long poles on this card are hc (30 %), the Q8_0 dense path (30 %) and the expert rows (12 %)** —
`k_ring` is fourth at 6.9 %, the router fifth at 5.1 %. They are not equivalent work: hc is a
wave64 kernel redesign (174 launches a round, 5.6–7.2 KB LDS); `k_q8s` is integer-dot territory where
**gfx900 has no dot instruction either** — `strata_hip.h` excludes it from `__builtin_amdgcn_sdot4` and the
shim takes the four-multiply path (the shipped object shows 67,456 `v_mul_i32_i24_sdwa`, zero `v_bfe_i32`), so
it is an emulated exact integer matvec, and its compile-time tiling choices were measured null
([NOTES_Q8S_TUNING.md](NOTES_Q8S_TUNING.md));
the expert rows are already half-taken by `FNX_ROWS_W`; and `k_ring` is an engine-architecture cost (no P2P
on this box) rather than a kernel tune.

Acting on that: `hc.cuh` was reverted to its pre-merge kernel, which restored 16/16 byte-identical first-token
logits and moved decode from 51.8 to 57.8 with the switches off, 68.6 → **79.3** with them on
([scream-qwen4-gfx900](scream-qwen4-gfx900.md), "The hc arm"). The trace named the kernel before the A/B tested it — which is the
order this page exists to enforce: rank with the trace, confirm with the A/B.

## 9. Testing one kernel on its own — the `k_hc` harness (2026-12-06)

Re-launching Scream to measure a kernel costs a 70 s load plus a 25 min rebuild, which is why the
`hc.cuh` question sat as a guess for a day. `engine/tools/hc_bench.hip` removes both costs: it compiles
**`kernels.cu` as its own TU with `FNX_KPART=3`** (the part that holds `hc_read`) and drives `hc_read`
directly, so the launch geometry, the barrier grid, the scratch layout and the entry point are the engine's
own rather than a re-implementation.

```
bash engine/tools/build-hc-bench.sh          # ~95 s, flags copied from build.sh
$OUT/hc_bench [T] [iters]                    # T = window rows 1..16 (default 3), iters default 200
```

It prints a per-call time and a checksum of every output (`mixed`, `R`, `inject`, `part`). That pair is the
whole point: the timer says whether a rewrite is faster, the checksum says whether it is the *same sums* —
the equality test that used to need a full model load now takes 200 launches (a fifth of a second of GPU).

`build-hc-bench.sh` writes to scratch by default; pass a directory to keep build output elsewhere. Two
pieces had to match `kernels.cu` exactly to compile outside it: the `#undef __vsubss4 …` block before the
ggml headers (the tree's compat header has those as macros, ggml's HIP header defines functions with the
same names) and including `hc.cuh` **inside `namespace fnx`**. The harness also stubs `fnx::q8_twins()`,
which only part 0 defines.

**Measured on the lane build (q35, hc reverted, 125 W):**

| run | per call | | knob | per call |
|---|---:|---|---|---:|
| T=1 | 38.1 µs | | grid 56 (default) | 117.3 µs |
| T=2 | 95.5 µs | | grid 32 (walk form) | 126.3 µs |
| T=3 | 117.2 µs | | grid 16 | 196.0 µs |
| T=4 | 131.3 µs | | `FNX_HC1=0` (no one-barrier form) | 121.5 µs |
| T=8 | 172.5 µs | | `FNX_HC_F16=1` | 158.2 µs |

Every grid and barrier variant returned **identical checksums**; only `FNX_HC_F16=1` changed them, which is
the expected control (different arithmetic) and proof that the checksum is sensitive. These times match the
in-engine trace (98–117 µs per call), so the rig is representative.

**What the rig says about the kernel.** Per call it must read ~4 MB of weights (`w_down` LR×D = 2 MB int8,
`w_up` the same), which at 484 GB/s is a **8.3 µs floor** — and it measures 117 µs, so it runs **~14× off the
memory line** while doing only 4.2 M MACs. It is neither bandwidth- nor compute-bound; it is bound by
structure: **56 blocks on 64 CUs**, each block **544 threads = 9 wavefronts**, against a CU that holds 12 at
the 84 VGPRs the compiler chose and **32 in all** — this part's wave ceiling is 32, not the documented 40
(measured on PER720, `~/Desktop/MI25-programming.md` §3.1) — plus two grid barriers whose
all-blocks-resident requirement is what pins the grid at one block per CU. That is the rewrite's target. The one degree of freedom that is provably bit-identical is the **row
split**: a row's down dot lives inside its block and the reduce step's slice order is untouched. Splitting
**columns** would reorder the float adds and change bits; do not.

### The row split, measured (2026-12-06)

`H_RG` 2 → 4 (112 blocks of work over the 64 the grid can hold) plus `H_TPRU` 16 → 8, which is what lets the
block be **320 threads** instead of 544: commits `696aa1a` and `4158f5e`. All numbers `hc_bench`, 200 calls,
both cards at the 125 W cap, T = window rows, FNV checksum over `mixed`/`R`/`inject`/`part`:

| T | 1 | 2 | 3 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| before (µs) | 39.2 | 96.3 | 117.9 | 145.1 | 171.1 | 270.8 |
| after (µs) | 38.7 | 52.9 | **61.9** | 75.2 | 111.7 | 183.4 |

Every checksum at every T is byte-identical to the pre-change kernel — **but that checksum set was too
narrow, and the engine's 16-vector gate found what it missed** (next paragraph). At T=3, the window decode
spends its time in, that is **−47 %**. `FNX_HC1=0` (two barriers) is now the faster arm at every T; before
the change the one-barrier form was ahead by ~4 µs.

**The harness had three blind spots and the gate walked through all of them.** `hc_bench` passed
`q8 = nullptr` and `bo = nullptr`, so the `q8_1` twin the engine always consumes (`a.q8`/`a.tq`/`a.td`) and
the residual term that makes `R` an output were never exercised; it also checksummed only `part[]`, leaving
`ssp` (the square sums every `rs` comes from), `loq` and `lod` unobserved. Commit `2459175` adds those arms
(`./hc_bench [T] [iters] [q8] [bo]`, `HC_DUMP_SSP=1`). With them the two kernels are byte-identical on
`part`, `R`, `q8`, `tq` and `td` at every T — and `ssp` differs by **one ULP** in 2 of 84 entries at T=3.

**Why the bits move: unknown, and the first explanation offered was wrong.** The first account here was that
the square sum reduces over the block's warps (`for (w = 0; w < H_DT/32; ++w) v += red[t][w]`, 17 terms at
544 threads and 10 at 320) and that the compiler groups 17 differently from 10. A peer review disassembled
both engine binaries and refuted it: both reduce as **one strictly serial ascending chain** starting at
`0 + red[0]`, and the 544-thread build's seven extra terms are exact `+0.0f` from the warps whose threads sit
past `H_SL` (their `r[k]` is 0, so `wsum(0*0)` is +0.0). Adding +0.0 is exact, so the trip count cannot move
a bit — and the failed padding experiment is the expected result of that, not evidence for the story. The
suggested replacement, FMA contraction of the square into the first shuffle add (`v_fma_f32 r,r,shfl(r*r)`
in the 320 build against `v_mul_f32` + `v_add_f32` in the 544 one), was tested by pinning it with
`__fmul_rn`: it changed nothing (0 of 84 `ssp` entries moved), so it is unconfirmed — though the review
disassembled a different instantiation (`<3,false,false,false>`) from the one the harness runs
(`<3,true,false,false>`), so that test does not settle it either. **The cause of the 1-ULP `ssp` difference is
localised, and it is the reduction's own codegen.** An `HC_DBG_RED` hook (commit `eedc480`, compiled out of
the shipped kernel) dumps `r[]` per thread and `red[]` per warp. At one state — four `hc_read` calls, `q8` and
`bo` on — between the two kernels:

| quantity | differ |
|---|---|
| `r` per (slice, column, token) | **0 of 24,192** |
| `red` per (slice, token, warp) | **0 of 840** |
| `ssp`, both builds instrumented | **0 of 84** |
| `ssp`, both builds uninstrumented | 7 of 84 |
| old build, instrumented vs not | 7 of 84 |
| new build, instrumented vs not | 0 of 84 |

So the inputs to the reduction are bit-identical, and the **reference build's own `ssp` moves when its codegen
moves** — one debug branch changes seven entries at the same state with the same inputs. The difference is a
codegen artifact inside the reduction, and, decisively for the gate, the *serial* (canonical) form the
instrumented builds both take does **not** reproduce the uninstrumented old value either: no source-level pin
makes the row split byte-identical to the reference, because the reference is tied to its own compiled
reduction. This also qualifies the peer review's reading — both chains look serial in the disassembly, but the
shipped old build's value is not the plain serial sum of its own `red[]`.

What is measured and stands: `ssp` differs by **one ULP in 11 of 84 entries** (not 2 — an earlier count read
only the first 28), every other kernel output is byte-identical, and the engine's 16-vector gate reads 0/16
identical with 15/16 argmaxes unchanged. The logit deltas are dense, not a discrete routing jump: max 2.26
occurs on a prompt whose argmax did *not* move, and the one prompt that did move (p10) has a 0.0295 top-2 gap
crossed by ±0.06 shifts, both smaller than that prompt's mean |delta| of 0.092. So "the router flipped an
expert" is not established either.

**Two findings changed the plan the paragraph above laid out, and both were measured:**

- **Two blocks a CU do not exist for this kernel.** At 544 threads it wants ~144 VGPRs, and
  `__launch_bounds__(544, 1)` derives a 3-wave/SIMD occupancy target that caps it at **84**: the compiler
  then spilled **28 dwords a lane (116 B) to scratch** — 60 `buffer_store_dword` spill instructions in the
  ISA, and at 30,464 lanes 3.5 MB written and read again per call on top of the 4.4 MB of weights. Two
  544-thread blocks need 91,392 of the 65,536 VGPRs in a CU, so they cannot co-reside at any setting. At 320
  threads the cap is 128 and **`Scratch_Size` is 0**.
- **The grid is still the CU count.** `FNX_HC_GRID=96` or `112` on 64 CUs **faults**
  (`HSA_STATUS_ERROR_MEMORY_FAULT`): the extra blocks are not resident, the barrier gives up after its 2e9
  clock timeout, and the blocks then run out of step. So 112 blocks of work run on a grid of 64 — 48 blocks
  take two down shares, 16 take one — and a change that raises `H_BLOCKS` without watching the grid will read
  as correct in the source and wedge the card in practice.
- **Two blocks a CU were tried properly, and the arithmetic that says they fit is not sufficient.** At 320
  threads the wave ceiling alone allows six blocks a CU (MI25 notes §3.2), and `__launch_bounds__(320, 3)` —
  the second argument is *waves per EU*, not blocks — puts the compiler at 84 VGPRs, which is 3 waves/SIMD
  and 12 waves/CU, i.e. room for two 5-wave blocks. It still does not work: at that cap the kernel spills
  again (88–120 B a lane, `private_seg_size` in the driver's hang report), T=3 goes from 61.9 to **105.8 µs**,
  and a grid of 112 still faults. So the spill, not the wave ceiling, is what makes the second block
  unaffordable, and buying it costs 70 % — far more than the extra waves are worth. *Why* 112 blocks still
  do not become resident at 12 waves/CU is unknown: per-CU scratch is the candidate and it is not measured.

**Read the register and scratch columns before theorising about occupancy.** `rocprofv3 --kernel-trace`
carries `VGPR_Count`, `Scratch_Size` and `LDS_Block_Size` per dispatch, and the compiler's own account is one
flag away (`-Rpass-analysis=kernel-resource-usage` prints `ScratchSize [bytes/lane]`, `VGPRs Spill` and an
`Occupancy [waves/SIMD]` per kernel). A nonzero `Scratch_Size` on a kernel that is neither bandwidth- nor
compute-bound is the first thing to look at, not the last.

**Known gaps in the harness itself** (found by peer review of the row-split work, none of them affecting
any result quoted above, all still open):

- **The per-region `lod` hash is not `lod`.** `hc_bench.hip` computes its `loq` stride as `T*LR/4` floats
  while `hc_read` reserves `T*LR/2` (the f16 size), so the printed `lod` column reads the middle of the
  `loq` reserve — constant zeros on the int8 path. The aggregate `scratch` hash does cover the real `lod`,
  so nothing is missed, but a reader of the per-region line is misled. Fix: `nq = T*LR/2`.
- **`err` is printed, never enforced.** `grid_sync` breaks out of its wait loop on a timeout and sets bit 4
  rather than stopping, and both the harness and the engine print the value without failing on it. A run
  whose barrier timed out therefore still reports a number. Fix: `if (err) return 1;` in `hc_bench`, and a
  host-side check of `ring.err` bit 4 in the engine.
- **`w_inj = nullptr` has no arm.** The engine passes it for the head and mix projections (`engine.cu:2061,
  2149, 2239, 2351`), which changes the last row group's bound to `LR` and leaves part rows `LR..LR+HC-1`
  unwritten; the harness always passes a real `w_inj`. Coverage was verified exact by enumeration, but the
  partition the engine uses for those layers is not the one the harness hashes.
- **`H_DT` is symbolic in `__launch_bounds__(H_DT, 1)`**, so the lint tool's BLOCK SIZES section cannot see
  the 320-thread block that is the whole point of the row split; it prints only 32/64/128/256/1024.

## 10. A double-precision CPU reference — the A/B with a derived tolerance (2026-12-06)

Every oracle this lane had until now was another engine, and every one of them has a noise floor larger
than the effects in dispute: llama.cpp against *itself* differs by a median KL of 0.0433, while the kernel
changes under argument are ~1e-7 relative. An oracle that noisy cannot arbitrate. A host reference does
not have that problem, because its own error is negligible by construction: float64 arithmetic carries
~1e-16, nine orders below float32's ~1e-7, so a comparison against it measures the GPU and nothing else.

**`ref_hc.py`** (in the run's artifacts, `artifacts-2026-12-06/qwen4-hc/` under the model dir) recomputes all of
`k_hc` in numpy float64 — the residual term, `xs`, the square sums, the per-32 int8 quantisation, the
down dots against `w_down`'s int8 with its f16 scales, the bf16 inject rows against the *float* xs, the
`rs`/`lo`/inject reduce, `lo`'s quantisation, the up dots, the mean over streams and the `R` write-back.
It reproduces the harness's inputs from `hc_bench`'s own LCG rather than needing them dumped.

```
HC_DUMP_ALL=/tmp/hc_T3 FNX_HC1=0 hc_bench 3 0 1 1      # writes .{mixed,inject,R,scratch,meta}
ref_hc.py 3 /tmp/hc_T3 --bo                            # compares, per output, against a bound
```

**Measured on the row-split kernel, T = 1..16, all sixteen passing** (relative error against the double
reference; the bound is the float32 budget, `gamma_n` for a reduction of n terms):

| T | mixed | inject | R | ssp | part | lod | loq (int8) |
|---|---|---|---|---|---|---|---|
| 1 | 1.4e-7 | 9.2e-8 | 1.2e-7 | 1.6e-7 | 1.2e-7 | 1.4e-7 | 256/256 exact |
| 3 | 1.6e-7 | 8.5e-8 | 1.2e-7 | 1.8e-7 | 1.5e-7 | 2.5e-7 | 768/768 |
| 16 | 3.5e-7 | 1.2e-7 | 1.2e-7 | 1.9e-7 | 1.4e-7 | 1.1e-7 | 4096/4096 |
| bound | 1e-6 | 1e-6 | 1e-6 | 2e-5 | 1e-5 | 1e-6 | exact |

The int8 path is **exact**, as expected: gfx900 has no `dot4`, so the integer dots are emulated in exact
int32 and a CPU reproduces them bit for bit; only the scaling and accumulation are float.

**Three things had to be modelled in float32, and each was found by the reference disagreeing with a
*trusted* build** — which is the point of validating it against one:

1. **The quantisation is a step function.** `roundf(v/sc)` flips ±1 when `v` moves by 1e-7, so an `xs` or
   `lo` carried in float64 puts the codes in the wrong bin at the ties the harness's rational inputs make
   (its LCG values are integers over 64, so exact ties are common, not rare). Both quantisations are now
   computed in float32 from float32 inputs.
2. **`roundf` is half *away from zero*;** numpy's `round()` is half to even and differs exactly at those
   ties. (`sign(x) * floor(|x| + 0.5)`.)
3. **`rprime` is `fmaf(bo, 2*sigm(inj/HC), R)` in float32** — one rounding. Computing it in double differs
   by an ULP, which the quantisation then turns into a ±1 code: at T=11 that alone put `part` 6e-4 from
   the GPU on one (slice, token) pair out of 308, against 9e-8 everywhere else. `math.fma` elementwise fixes
   it.

Each of these showed up as a *large* disagreement (6e-4 relative, 600x the bound) with every kernel
identically — which is how a model bug is told from a kernel bug: if all three builds disagree with the
reference by the same amount, the reference is wrong.

**What it does and does not settle, measured rather than assumed.** The merged `hc.cuh` of `6333b71` —
the kernel this lane reverted after it moved a first token — differs from the pre-merge one by
`mixed` **2.384e-07**, `inject` 5.8e-11, `R` zero and `ssp` in 10 of 112 entries at T=4. That is the same
class as the row split's change (2.448e-07 on `mixed`, one ULP on `ssp`). So the reference certifies both
kernels as computing the right function, and **cannot** arbitrate between two variants that differ at the
float32-rounding level. Its discriminating power is structural error — a wrong index, a wrong scale, a
missed row, a changed convolution — which shows at percent level. It is the "is this the right function"
gate; it is not, and cannot be, the "which rounding is right" gate.

## Limits and open items

- No rocprof-compute, so no derived occupancy or roofline: the ratios above are hand arithmetic.
- PC sampling (`--pc-sampling-method`) is advertised by `rocprof-sys-run` but **untested on
  gfx900**; if it works it would attribute stalls to source lines, which nothing else here does.
- `--attach` unusable (`ptrace_scope=1`), so every traced run includes a load.
- Our own unexplained reading: `SQ_WAVES=256` on a 16,384×256 memset fill. Not reproduced.
- **`rocpd2csv` is broken on TheRock 10.3**: `ImportError: … libpyrocpd.cpython-314-…so: undefined symbol:
  sqlite3_threadsafe`. So the "use rocpd and rocpd convert" path in the tool's own help is closed on this
  stack, and a raw `.dat` cannot be converted with the shipped tools.
- **Anything launched from a Hermes worker terminal is OOM-killed at ~4 GB anonymous RSS** (the engine is
  34 GiB). Both the trace and the counter run must go through `systemd-run --user --collect -p
  MemoryMax=140G`, which keeps the engine outside the worker cgroup while still leaving rocprofv3 as the
  engine's parent.
- The kernel-trace timestamps are GPU-side (ns, monotonic since init) and include dispatch
  overhead; compare kernels within a run, not across runs, unless the cap and clocks match.

## Provenance

Candidate ranking and the 212 B row: gfx900-lint. The gap being chased, and the measured
power: [scream-qwen4-gfx900](scream-qwen4-gfx900.md). Examination list and stack rules: gfx900-porting-checklist.
Card facts (`rocminfo`: 64-lane wavefront, 64 KB LDS, 64 B line, 484 GB/s): mi25.
