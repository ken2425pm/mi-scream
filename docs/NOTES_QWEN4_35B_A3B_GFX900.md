# NOTES — Qwen4-35B-A3B on gfx900

| | |
|---|---|
| **LLM** | **Qwen4-35B-A3B** — MoE, 35B total / ~3B active, UD-Q4_K_XL |
| **GPU** | 2 × AMD Radeon Instinct **MI-25** (Vega10, **gfx900**), 16 GB HBM2 each |
| **Build** | `Q35=1 bash build.sh` → `build-gfx900-q35/mi-scream` |
| **Geometry** | `N=2048, HC=4, LR=256, NL=40, NEXP=256, TOPK=8, FF=512` |
| **`k_hc` shape** | `H_RG 4 / H_TPRU 8` — **320 threads**, 128 VGPRs, no spill |
| **Status** | the measured product: full 500+500 and the throughput record |
| **Also see** | [NOTES.md](NOTES.md) (shared traps and gates), [NOTES_QWEN3_8_FLASH_NEXT_177B_GFX900.md](NOTES_QWEN3_8_FLASH_NEXT_177B_GFX900.md) |

Rule as in `NOTES.md`: no dates, no measured numbers — only the checksums that are gates.

## Why this model gets the row split

`H_UB = LR/32 = 8`, and `H_TPRU = 8`, so `H_UB <= H_TPRU` holds and the up phase fits the 320-thread block:
`H_RG 4 / H_TPRU 8`. That is the shape where the register cap goes to 128 VGPRs and nothing spills; at 672
threads the same arithmetic is held at 84 VGPRs and spills ~116 B a lane. Any change that raises `H_TPRU` above 8
here, or sets it below `LR/32`, breaks this model or Flash-Next — check both with `-fsyntax-only`.

`H_SL = (D/32 + H_NS - 1)/H_NS * 32 = 320`, so the exact-sum `ssp`'s `r2[T][H_SL]` stages 320 floats a token.

## Gates for this model

Run in this order; a kernel change is not done until the first two pass.

```sh
# 1. bit-identity, T=1..16 (hc_bench prints per-call µs too, so take cost and correctness together)
for T in $(seq 1 16); do ./hc_bench $T 200; done

# 2. the clean reference — a shared-memory hazard changes this BETWEEN calls, so compare two runs
./hc_bench 2 400        # mixed 355e99a753f42a6a when the kernel is right
```

- `T=2` reference checksum: **`mixed 355e99a753f42a6a`**.
- Token streams (full 500+500, `FNX_KV8=1`): **`e4109927cbd7f5d91789e456646c1f7d`** (GSM8K) and
  **`69bd37442fb457277777d0c4d8ae7143`** (MMLU). Identical streams imply identical scores; a differing stream is
  the interesting result whatever the score did.
- Scores and throughput are in `docs/scream-qwen4-gfx900.md`, each attached to its cap and switches.

## Traps specific to this shape

- **The draft layer is required.** The engine wants `--mtp nextn` plus a draft vocabulary; without it the binary
  exits rather than degrading. On PER720 a Qwen4 MTP pack exists at `/media/ken/ssd_256/qwen4-pack-trunk40/`
  (`dense.bin` and friends).
- **`bo=1` cannot be used to judge determinism.** It rewrites `R` every call, so two calls are not two runs of the
  same input. Use `bo=0`.
- **`FNX_HC1` (the `q8_1` twin) is not implicated** in the `T=2` hazard: with `q8=0` the build still raced.
- **The `w_inj = nullptr` arm is not implicated either:** with the inject rows removed it still raced.
- **Three probe builds masked the hazard on this exact shape** — an independent read-back, an operand capture, a
  pre/post mirror. Do not rebuild them; see `NOTES.md` §3.
- **Two runs, not one.** A single clean run of a racing build is the normal case, not evidence.

## Verifying a claim about this model

| claim | check |
|---|---|
| "the kernel is unchanged" | `T=1..16` checksums, then `T=2` twice |
| "output is unchanged" | the `mixed`/`R`/`inject`/`part` hashes **and** the two stream md5s |
| "it is faster" | same cap, same switches (`FNX_ROWS_W=1 FNX_ROWS_WRB=16 FNX_FOLD_ALL=1`), interleaved medians |
| "the race is gone" | 39 calls twice, plus which specialization ran — `grid == H_BLOCKS` selects the straight-line body |
