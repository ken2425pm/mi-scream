# Notes for anyone working on the engine

This is the engineer's notebook: the things that bite, that are not "how do I build it" (that is `GUIDE.md`) and
not "what does it measure" (that is `scream-qwen4-gfx900.md`). Invariants, gates, dead ends, harness quirks.

**Two rules for keeping this file worth reading.** No dates. No measured numbers. Those belong in commit
messages and in `docs/scream-qwen4-gfx900.md`, where they are attached to the conditions that produced them. A
note here should still be true after the next build; if it is not, it belongs somewhere else. Identifiers that
*must not drift silently* — checksums, hashes — are the one exception, because a gate that rots is worse than no
gate.

---

## 1. The geometry is compile-time, and it is one model per binary

`engine/src/model.hpp` fixes `N`, `HC`, `LR`, `NL`, `NEXP`, `TOPK`, `FF` with `constexpr`. `FNX_Q35=1` selects
Qwen4-35B-A3B (`LR=256`); the default selects Qwen3.8 Flash-Next (`LR=320`). A build is one of them, never both,
and the same source is compiled twice for the two products.

The 27B geometry is in the tree and still compiles, but it is **un-supported**: nothing builds, tests or measures
it, and the row-split geometry has never been validated at its widths.

### The up phase needs one lane per lo block

`H_UB = LR/32` lo blocks, so the up weights want 8 lanes at `LR=256` and **10** at `LR=320`. The kernel asserts
it:

```c
static_assert(H_UPC * H_TPRU < H_DT && H_UB <= H_TPRU, "the up lanes, and the block's last thread free for the barrier");
```

Search for the symbol rather than a line number; it moves. This is why the row split (`H_RG 4`, `H_TPRU 8`, a
320-thread block) applies **only where `LR <= 256`**, and `LR=320` keeps the pre-merge `H_RG 2 / H_TPRU 16`
(672 threads). A change that sets `H_TPRU = 8` unconditionally compiles for Qwen4 and fails for every other model,
so check both with `-fsyntax-only` before spending a long build on it.

### Two budgets that decide whether a shape is even launchable

- **LDS: 65,536 B per block.** The exact-sum `ssp` stages `r2[T][H_SL]` floats in shared memory, so both the
  token count and the row width count. A shape can compile and then fail at launch.
- **VGPR: 84 is the launch-bound ceiling at 672 threads.** That form spills ~116 B a lane to scratch; the
  320-thread form gets a 128-VGPR cap and spills nothing. The register cap, not the arithmetic, is what the
  re-partition actually bought.

### `kernels.cu` needs one object per part

`-DFNX_NPART=9 -DFNX_KPART=0..8`, one translation unit each. It refuses to compile without them, which is the
compiler being helpful rather than awkward.

---

## 2. What "verified" means here

Four gates, in increasing cost. A kernel change is not done until the first two pass; a release needs all four.

1. **Bit-identity at `T=1..16`.** `hc_bench T 200` and compare `mixed`, `R`, `inject`, `part`, `scratch`, `ssp`,
   `loq`, `lod` against the recorded set. A difference is the finding, not noise.
2. **The clean reference.** For Qwen4, `T=2` gives `mixed 355e99a753f42a6a` when the kernel is right. A build with
   a shared-memory hazard changes it *between calls*, so compare two runs, not one.
3. **Token streams, not scores.** Full 500+500 by stream md5 — `e4109927cbd7f5d91789e456646c1f7d` (GSM8K) and
   `69bd37442fb457277777d0c4d8ae7143` (MMLU) on Qwen4 with `FNX_KV8=1`. Identical streams imply identical scores;
   a differing stream is the interesting result whatever the score did.
4. **Throughput at a stated cap.** A decode figure without its power cap and its switches
   (`FNX_ROWS_W=1 FNX_ROWS_WRB=16 FNX_FOLD_ALL=1`) is not a number. Greedy is a per-build ceiling and is not
   comparable across builds, because a kernel that loops its drafts is trivially accepted.

`hc_bench` prints per-call microseconds, so correctness and cost come out of the same run. Take both.

---

## 3. Dead ends — do not spend a day re-running these

**Instruments inside `k_hc`'s pass window mask the `T=2` hazard.** An added read, a live register, a per-thread
loop over the plane: each one made the fault disappear. Three probe builds were written and all three masked
(the independent read-back, the operand capture, the pre/post mirror). The lesson generalises: on this kernel, an
instrument that perturbs the schedule is not an instrument.

**The hazard is one template specialization, not the kernel.** It needs `ONE=true` and `WALK=false` — the
straight-line body selected when `grid == H_BLOCKS` — at `T=2`. The same source compiled as the walk form (the
`do/while` body used when `grid < H_BLOCKS`) is clean at every grid, and forcing the walk form at the full grid is
bit-exact at `T=1..16` but costs a noticeable slice of decode. The two specializations' pass windows are
instruction-for-instruction identical, so the trigger is set up by the code around them, not inside them; that is
also why every in-window instrument masks.

**It is not the access width, the address, the bank, the lane, or the word's prior content.** Each of those was
excluded by measurement before the specialization was found. If a theory needs one of them, it needs a new
measurement.

The shipped answer is a reschedule (convert the up scale at the load, so nothing spills), not a repair of a
mechanism nobody has identified. That is deliberate: a fix that is bit-exact at `T=1..16` and reproduces the token
streams is a fix, even when the mechanism stays open.

---

## 4. Harness quirks

- `HC_REPS > 1` with `HC_DUMP_GSRB` unset throws `hc_read: invalid argument` on the second rep; pointing the
  variable at any path makes the same binary complete. Unexplained, so the drivers always set it.
- `hc_bench` refuses an input generator that repeats itself (splitmix64 by default). A silent constant-generator
  run looks like a passing test and proves nothing.
- An output buffer that was never written must be provable as unwritten; the harness checks that rather than
  trusting a zero.

---

## 5. Numbers hygiene

- A name is not a hash. Binaries in this project's history have carried names that described a different build;
  quote the `sha256` and the switches with any number.
- Every throughput figure carries its cap. The same engine reads very differently at 75 W and 125 W, and prompt
  work is clock-bound at the cap.
- Two engines that differ in one file can differ substantially end to end. Before attributing a delta to a box,
  a driver or a thermal state, diff the kernel and check the shared-memory footprint.
- "It is faster" from a single run is not a measurement. Interleave the arms, take medians, and keep the per-call
  cost from the same run.
