# NOTES — Qwen3.8 Flash-Next 177B on gfx900

| | |
|---|---|
| **LLM** | **Qwen3.8 Flash-Next 177B** — MoE, UD-Q4_K_XL |
| **GPU** | 2 × AMD Radeon Instinct **MI-25** (Vega10, **gfx900**), 16 GB HBM2 each |
| **Build** | `bash build.sh` (default, `FNX_Q35=0`) → `build-gfx900/mi-scream` |
| **Geometry** | `N=2560, HC=4, LR=320, NL=48, NEXP=512, TOPK=10, FF=640` |
| **`k_hc` shape** | `H_RG 2 / H_TPRU 16` — **672 threads**, 84 VGPRs, ~116 B a lane spilled |
| **Status** | supported; **kernel-verified only** — no end-to-end run on PER720 yet (see the blocker below) |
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

The kernel can be gated without a model: build `hc_bench` with `FNX_Q35=0` and run it. This is the only gate this
model has passed so far, and it is what proves the shape launches at all.

```sh
# build the harness for the LR=320 geometry, then:
for T in 1 3 8 16; do ./hc_bench $T 100; done     # watch "err bits": 0x0 means no barrier error
```

Recorded references from the shipped kernel — re-record deliberately when the kernel changes, never quietly:

- `T=2`: **`mixed aefe771efd30fa8e`**, `R 1094e0305fa4b0a3`, `inject bd7dccdd29e2baf5`, `part 16ebef635ee97da9`
- `T=3`: **`mixed f441c04e93e2279c`**, `R 307ecaf7c26cebf4`, `inject 914ab9366fe87313`, `part 8c15f85037dd275d`
- `T=3` scratch: `e838e88966434204` (`ssp dad9937d8991b3f2`, `loq ba5dd6b78e4a7083`, `lod a11671953e858723`)

No token-stream hashes exist for this model: it has never been run end to end here.

## The blocker: it will not load without its MTP draft layer

The engine requires both flags and exits with a message rather than degrading:

```
sfnx: sfnx runs as --serve
sfnx: --native and --mtp are required
```

`--mtp` points at a draft runtime directory (`dense.bin`, `dense.txt`, `experts.bin`). PER720 has such a pack for
Qwen4 and **none for Flash-Next**, so a Flash-Next *model* load cannot be tested on this box. A build is still
worth doing — it proves the geometry compiles and links — and `hc_bench` proves the kernel launches, but neither is
an end-to-end token.

If a Flash-Next pack appears, the smoke test is: `--serve --native <gguf> --mtp <pack> --max-context 4096
--batch 1`, one `GEN` line on stdin, and check for `DONE` rather than an exit.

## Traps specific to this shape

- **The 672-thread form spills.** A change that "just" adds a live value can push past the 84-VGPR ceiling and
  cost more than it saves. Compare the spill count, not only the time.
- **Two blocks per CU are not available** at this footprint; the grid runs one block a CU, so grid size and
  occupancy are not independent knobs.
- **`--vision` is not required** for text-only use, even though the probe templates pass it.
- **The kernel that ships here also carries the exact-sum `ssp`**, whose cost is decode-side and was measured on
  Qwen4. Do not carry that figure across; measure this shape.
