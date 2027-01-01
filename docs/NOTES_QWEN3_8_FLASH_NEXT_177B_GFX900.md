# NOTES — Qwen3.8 Flash-Next 177B on gfx900

| | |
|---|---|
| **LLM** | **Qwen3.8 Flash-Next 177B** — MoE, UD-Q4_K_XL |
| **GPU** | 2 × AMD Radeon Instinct **MI-25** (Vega10, **gfx900**), 16 GB HBM2 each |
| **Build** | `bash build.sh` (default, `FNX_Q35=0`) → `build-gfx900/mi-scream` |
| **Geometry** | `N=2560, HC=4, LR=320, NL=48, NEXP=512, TOPK=10, FF=640` |
| **`k_hc` shape** | `H_RG 2 / H_TPRU 16` — **672 threads**, 84 VGPRs, ~116 B a lane spilled |
| **Status** | supported; loads and decodes end to end on PER720 with its MTP draft runtime (see below) |
| **Also see** | [NOTES.md](NOTES.md) (shared traps and gates), [NOTES_QWEN4_35B_A3B_GFX900.md](NOTES_QWEN4_35B_A3B_GFX900.md) |

Rule as in `NOTES.md`: no dates, no measured numbers — only the checksums that are gates.

## Why this model does *not* get the row split

`H_UB = LR/32 = 10`, which is greater than the row split's `H_TPRU = 8`, so the up phase cannot be covered by the
320-thread block and `static_assert(H_UB <= H_TPRU)` fails. This model keeps the pre-merge geometry: `H_RG 2 /
H_TPRU 16`, 672 threads. That form sits at the 84-VGPR launch-bound ceiling and spills to scratch; the register
cap, not the arithmetic, is what the 320-thread form buys, and at `LR=320` it is not available.

`H_SL = (D/32 + H_NS - 1)/H_NS * 32 = 384`, so the exact-sum `ssp`'s `r2[T][H_SL]` stages 384 floats a token —
24,576 B at `T=16`. It fits under the 65,536 B block budget, but the margin is thinner than at `LR=256`, and it is
the largest single consumer of shared memory in this shape.

**Do not assume a 27B result transfers here.** 27B also has `LR=320`, but `N=5120` ⇒ `H_SL = 736` ⇒ `r2` alone is
47,104 B. Same arch, same `LR`, very different budget. 27B is un-supported regardless.

## Gates for this model

The kernel can be gated without a model: build `hc_bench` with `FNX_Q35=0` and run it. It needs no weights and
no draft runtime, and it is what proves the shape launches at all; the model-level gate is the load smoke below.

```sh
# build the harness for the LR=320 geometry, then:
for T in 1 3 8 16; do ./hc_bench $T 100; done     # watch "err bits": 0x0 means no barrier error
```

Recorded references from the shipped kernel — re-record deliberately when the kernel changes, never quietly:

- `T=2`: **`mixed aefe771efd30fa8e`**, `R 1094e0305fa4b0a3`, `inject bd7dccdd29e2baf5`, `part 16ebef635ee97da9`
- `T=3`: **`mixed f441c04e93e2279c`**, `R 307ecaf7c26cebf4`, `inject 914ab9366fe87313`, `part 8c15f85037dd275d`
- `T=3` scratch: `e838e88966434204` (`ssp dad9937d8991b3f2`, `loq ba5dd6b78e4a7083`, `lod a11671953e858723`)

No 500+500 token-stream hashes are recorded for this model: the end-to-end gate so far is the load smoke below,
not a scored stream.

## The MTP draft layer: it is on the box, and the load passes

The engine requires both flags and exits with a message rather than degrading:

```
sfnx: sfnx runs as --serve
sfnx: --native and --mtp are required
```

`--mtp` points at a draft runtime directory (`dense.bin`, `dense.txt`, `experts.bin`). Qwen4's draft layer is inside
its own GGUF and takes `--mtp nextn`; this model reads a directory instead, and Strata's pack at
`/home/ken/strata/mtp/rt` **is** the Flash-Next drafter: its `fc_embedding.weight` is 2560 × 2560, which is this
model's `embedding_length` (Qwen4-35B's is 2048).
`MtpFiles` in `engine/src/model.cpp` reads it as it stands — the names from `dense.txt`, the Q2_0 `experts.bin`
(512 × 1,382,400 B; `q2_0` is the default, `FNX_MTP_EXPERTS=q2_0`) and the draft vocabulary from
`<mtp-dir>/draft_vocab.bin` (106,299 ids), so `--draft-vocab` is not needed.

**The load needs `FNX_EXPERT_RAM_GIB=58.0`**, with `FNX_EXPERT_DYN_GIB=20.16`, `FNX_ARENA=1`, `FNX_KV8=1`,
`FNX_MTP_NORM_STREAMS=1` and a route profile (`FNX_EXPERT_PROFILE=<tree>/engine/data/expert-routes.bin`). At the
production `51.571` the engine stops once the draft layer is in VRAM, and names the fix:

```
ERR FNX_EXPERT_DYN_GIB: VRAM short by <n> MiB on a card (<slots> slots): raise FNX_EXPERT_RAM_GIB by about 4 GiB
```

At 58.0 it loads to `READY`: `draft layer experts q2_0` is printed, the arena and VRAM are left with headroom,
and the engine reports `loaded` and a free K/V pool. The gate is the `ERR` line at 51.571 against `READY` at
58.0; the figures of the run are in the commit that added this paragraph, not in this note.

**The smoke gate**: `--serve --native <gguf> --mtp /home/ken/strata/mtp/rt --max-context 4096 --batch 1`, one
`GEN` line on stdin (no `--draft-vocab`), then a `DONE` line and readable `T` ids. On PER720 that gate passes:
the load reaches `READY`, `sfnx: loaded …` and one `GEN 32 temperature=0` request return `DONE` with coherent
text. What is still missing is throughput and accuracy cells for this shape, not a load.

## Traps specific to this shape

- **The 672-thread form spills.** A change that "just" adds a live value can push past the 84-VGPR ceiling and
  cost more than it saves. Compare the spill count, not only the time.
- **Two blocks per CU are not available** at this footprint; the grid runs one block a CU, so grid size and
  occupancy are not independent knobs.
- **`--vision` is not required** for text-only use, even though the probe templates pass it.
- **The kernel that ships here also carries the exact-sum `ssp`**, whose cost is decode-side and was measured on
  Qwen4. Do not carry that figure across; measure this shape.
