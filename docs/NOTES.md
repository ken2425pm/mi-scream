# Notes for anyone working on the engine

The engineer's notebook: what bites, that is not "how do I build it" (`GUIDE.md`) and not "what does it measure"
(`scream-qwen4-gfx900.md`). It is split **per model and per GPU**, because the geometry constants and the shape of
`k_hc` are per model: a note that is true for one shape is often false for the other.

| LLM | GPU | file |
|---|---|---|
| Qwen4-35B-A3B | gfx900 (MI-25) | [`NOTES_QWEN4_35B_A3B_GFX900.md`](NOTES_QWEN4_35B_A3B_GFX900.md) |
| Qwen3.8 Flash-Next 177B | gfx900 (MI-25) | [`NOTES_QWEN3_8_FLASH_NEXT_177B_GFX900.md`](NOTES_QWEN3_8_FLASH_NEXT_177B_GFX900.md) |
| 27B | — | un-supported: no notes, because nothing is built, tested or measured |

**Naming:** `NOTES_<LLM>_<ARCH>.md`, underscore-separated, one file per (model, GPU architecture) pair. Every file
opens with a header table naming its LLM, its GPU and its build, so a file found on its own says what it belongs
to. Add a row here when you add a file.

**Two rules for keeping these worth reading.** No dates. No measured numbers — those belong in commit messages and
in `docs/scream-qwen4-gfx900.md`, attached to the conditions that produced them. A note should still be true after
the next build. The exception is an identifier that *must not drift silently* — a checksum or a stream hash is a
gate, and a gate that rots is worse than no gate.

This file holds only what is true for **every** shape: the geometry contract, the shape of the gates, the dead
ends, the harness quirks, and numbers hygiene.

---

## 1. The geometry contract

`engine/src/model.hpp` fixes `N`, `HC`, `LR`, `NL`, `NEXP`, `TOPK`, `FF` with `constexpr`, and a build is **one
model**, never two: `FNX_Q35=1` for Qwen4-35B-A3B, the default for Qwen3.8 Flash-Next. The constants for each are
in its own file.

**The up phase needs one lane per lo block.** `H_UB = LR/32`, so the up weights want 8 lanes at `LR=256` and 10 at
`LR=320`, and the kernel asserts it:

```c
static_assert(H_UPC * H_TPRU < H_DT && H_UB <= H_TPRU, "the up lanes, and the block's last thread free for the barrier");
```

Search for the symbol, not a line number; it moves. This is the reason the row split (`H_RG 4 / H_TPRU 8`, 320
threads) applies **only where `LR <= 256`**, and why setting `H_TPRU = 8` unconditionally compiles for one model and
fails for the other. Check both with `-fsyntax-only` before spending a long build.

**Two budgets decide whether a shape is even launchable.**

- **LDS: 65,536 B per block.** The exact-sum `ssp` stages `r2[T][H_SL]` floats in shared memory, so the token
  count and the row width both count. A shape can compile and then fail at launch.
- **VGPR: 84 is the launch-bound ceiling at 672 threads.** That form spills to scratch; the 320-thread form gets a
  128-VGPR cap and spills nothing. The register cap, not the arithmetic, is what the re-partition bought.

**`kernels.cu` needs one object per part** — `-DFNX_NPART=9 -DFNX_KPART=0..8`, one translation unit each.

---

## 2. What "verified" means here

Four gates, in increasing cost. A kernel change is not done until the first two pass; a release needs all four.
The per-model reference hashes live in each model's file.

1. **Bit-identity at `T=1..16`.** `hc_bench T 200`, comparing `mixed`, `R`, `inject`, `part`, `scratch`, `ssp`,
   `loq`, `lod`. A difference is the finding, not noise.
2. **The clean reference, twice.** A build with a shared-memory hazard changes its checksum *between calls*, so
   compare two runs rather than trusting one clean result.
3. **Token streams, not scores.** Full 500+500 by stream md5. Identical streams imply identical scores; a differing
   stream is the interesting result whatever the score did.
4. **Throughput at a stated cap.** A decode figure without its power cap and its switches
   (`FNX_ROWS_W=1 FNX_ROWS_WRB=16 FNX_FOLD_ALL=1`) is not a number. Greedy is a per-build ceiling and is not
   comparable across builds, because a kernel that loops its drafts is trivially accepted.

`hc_bench` prints per-call microseconds, so correctness and cost come out of the same run. Take both.

---

## 3. Dead ends — do not spend a day re-running these

These are properties of `k_hc`, not of one model, so they are recorded once, here.

**Instruments inside `k_hc`'s pass window mask the `T=2` hazard.** An added read, a live register, a per-thread
loop over the plane: each made the fault disappear. Three probe builds were written and all three masked (an
independent read-back, an operand capture, a pre/post mirror). The lesson generalises: on this kernel, an
instrument that perturbs the schedule is not an instrument.

**The hazard is one template specialization, not the kernel.** It needs `ONE=true` and `WALK=false` — the
straight-line body selected when `grid == H_BLOCKS` — at `T=2`. The same source compiled as the walk form (the
`do/while` body used when `grid < H_BLOCKS`) is clean at every grid, and forcing the walk form at the full grid is
bit-exact at `T=1..16` but costs a noticeable slice of decode. The two specializations' pass windows are
instruction-for-instruction identical, so the trigger is set up by the code around them rather than inside them —
which is also why every in-window instrument masks.

**It is not the access width, the address, the bank, the lane, or the word's prior content.** Each was excluded by
measurement before the specialization was found. A theory that needs one of them needs new evidence.

The shipped answer is a reschedule (convert the up scale at the load, so nothing spills), not a repair of a
mechanism nobody has identified. That is deliberate: a fix that is bit-exact at `T=1..16` and reproduces the token
streams is a fix, even while the mechanism stays open.

---

**The `FNX_ARCH >= 70` branch is unreachable in this repository, and the IQ3_S count is three, not five.**
Six sites across five files (`moe_mma.cu`, `kernels.cu` twice, `attn_prompt.cuh`, `qsa.cuh`, `topk.cuh`)
carry the inherited tensor-core path, and each now says so in a comment. No build here sets
`FNX_ARCH >= 70`: `build.sh` hardcodes `-DFNX_ARCH=60` as a literal rather than an overridable default, and
`CMakeLists.txt` does not compile these files at all. Confirmed by preprocessing `moe_mma.cu` with the
build's own flags — **zero** symbols from `moe_mma_iq.cuh` survive. The branch is kept because it is the
upstream CUDA/MFMA design, not because it works: gfx900 and gfx906 have no matrix cores (MFMA starts at
gfx908), so wiring it up is a porting project, not a flag.

Live IQ3_S paths in the HIP build: **three** — `p100_iq_gemm.cuh` (prompt-path tiles), `p100_moe_rows.cuh`
(the decode row kernel), `tensor_convert.hpp` (host dequant at load). `iq3s_x.cuh` is generic over the
expert type and contains no `IQ3_S` reference at all; `moe_mma_iq.cuh` is the dead fourth, inside the branch
above. Anyone counting implementations for a quantisation decision should count three.

## 4. Harness quirks

- `HC_REPS > 1` with `HC_DUMP_GSRB` unset throws `hc_read: invalid argument` on the second rep; pointing the
  variable at any path makes the same binary complete. Unexplained, so the drivers always set it.
- `hc_bench` refuses an input generator that repeats itself (splitmix64 by default). A silent constant-generator
  run looks like a passing test and proves nothing.
- An output buffer that was never written must be provable as unwritten; the harness checks that rather than
  trusting a zero.

---

## 5. Numbers hygiene

- A name is not a hash. Binaries in this project's history have carried names describing a different build; quote
  the `sha256` and the switches with any number.
- Every throughput figure carries its cap. The same engine reads very differently at 75 W and 125 W, and prompt
  work is clock-bound at the cap.
- Two engines that differ in one file can differ substantially end to end. Before attributing a delta to a box, a
  driver or a thermal state, diff the kernel and check the shared-memory footprint.
- "It is faster" from a single run is not a measurement. Interleave the arms, take medians, and keep the per-call
  cost from the same run.
