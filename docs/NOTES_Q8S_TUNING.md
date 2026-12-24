# Q8_0 matvec tuning, 2026-12-12 (branch `q8s-tiling`)

Where this started: `k_q8s` was 33.0 % of a decode window (753,850 µs of 2,284,449), the largest
family. The two variants that own it — `k_q8s<3,2,true,false,1,4>` (188,355 µs) and
`k_q8s<2,2,true,false,0,0>` (125,708 µs) — move 11.8–12.3 MB per call at 283–297 GB/s, about 60 %
of the 484 GB/s line, while siblings using row-4 tiling reach 481 GB/s and the `SEG` forms reach
367 GB/s. That gap is what this branch went after.

**Geometry of those two variants** (correction to the first reading of the trace): they are
**2048-row matrices, 2 rows a warp, 8 warps a block, so 128 blocks** — 128 × 256 = 32,768 work items,
which is the number ROCpd puts in `grid_size_x`. The block count is work items ÷ workgroup size, not
`grid_size_x` itself; an earlier table of mine listed the work-item count as blocks and overstated
every launch by 256×. Against the 60 VGPR recorded at 256 threads, four blocks fit per CU, so a
128-block launch fills only half of what the register budget allows.

**Housekeeping about this file's numbers:** the `2a056506…` / `6d9d919b…` / `15d57df0…` values in the
table below are **binary sha256 hashes, not commits** — `git show` cannot resolve them, and the build
directories are gitignored, so those three builds no longer exist on disk. Re-checking a row means
rebuilding it from this branch with the switches named in the table.

`dense.cuh` already exposes the form and layout choices as compile-time bitmasks, and its own
comment states that every choice gives the same bits, so the experiment needed no kernel surgery —
`build.sh` now takes `Q8S_DEFS` and the masks can be overridden per build.

## Tried

| build | switches | per-prompt mean | vs shipped |
|---|---|---:|---:|
| shipped (`2a056506…`) | defaults | 92.55 | — |
| B (`6d9d919b…`) | `X2` +T=2, `MANY2` +T=2, `R4_T=2` | **92.91** | **+0.39 %** |
| C (`15d57df0…`) | every T gets xmad and the wide loops, `R4_T=1` | 92.50 | −0.05 % |

Measured back to back, same binary-independent protocol (G7, 15 requests, temp 0.8 seed 1, 128 new
tokens), same 125/125 W cap, per-prompt mean of the three medians. The stream gate on B is identical
to the archive: 40-item GSM8K `06e40fa1015d502b6e7fe02e4b0bea64`, 38/40.

## Conclusion

Both variants are inside the run-to-run spread (±0.4 %): B is a rounding-up, C is nothing. The
compile-time form/layout choices for these kernels are already at their optimum on this workload, and
"give every variant the fast forms" makes no difference — the fast siblings are fast because of *which
matrices* they serve, not only how they tile.

So the remaining ~40 % of the hot variants' time (11.8 MB in 39.6 µs is 24 µs of memory at line rate)
is not reachable through these switches. Candidate next attacks, none of them free:

1. **Fixed cost per call.** ~15 µs of the 39.6 is not bandwidth. A trace with `FNX_PROF` or a gap
   analysis across consecutive dispatches would show whether it is launch latency, the tail block, or
   the ring/segment bookkeeping around the launch.
2. **Fewer, larger calls.** If several of these matvecs could share one launch (the `SEG` machinery
   exists for exactly that), the per-call fixed cost would be paid once. That is a caller-side change
   in `kernels.cu`, not in `dense.cuh`.
3. **The dense path's share at all.** 33 % of the window for the dense matvecs of a 35B MoE is a
   property of where the model puts its non-expert weights; nothing in the kernel changes that.

Nothing here is merged to `main`; the branch exists so the experiment is reproducible and the negative
result is recorded rather than remembered.
