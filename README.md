# MI-Scream

**Scream's split MoE engine for AMD Radeon Instinct MI-25 (gfx900) and MI-50 (gfx906).**

A HIP port of [Scream-P100](https://github.com/Megla123/Scream-P100)'s two-card split engine: every layer split
across two cards, the experts resident in HBM, the cards' sums meeting in pinned host memory. It runs
**Qwen4-35B-A3B** and **Qwen3.8 Flash-Next 177B** on 2017-era AMD server cards.

![MI-Scream on 2x MI-25 16 GB: Qwen4-35B-A3B decode 92.4 tok/s, 32K prefill 1,447 tok/s, 125 W measured power cap (card art, the 2026-12-26 standard cells)](hip-gfx900/mi25-scream-results.png)

| Model, 2x MI-25 16 GB                  | Measured        | Power | Note                                                       |
| -------------------------------------- | --------------- | ----- | ---------------------------------------------------------- |
| Qwen4-35B-A3B, UD-Q4_K_XL — decode     | **92.4 tok/s**  | 125 W | +17 % over the exact-`ssp` build it replaces; G7 protocol, 15 requests, mean of the three prompt medians (re-measured 2026-12-24: 92.41) |
| Qwen4-35B-A3B, UD-Q4_K_XL — 4k filler prefill (legacy) | **1,132 tok/s** | 125 W | median of 3 reps (1,093–1,161), n=3, 4,000-token repeated-filler prompt, cold prompt; `perf.py`; filler is the legacy cell — NIAH prose is the standard |
| Qwen4-35B-A3B, UD-Q4_K_XL — 32k prompt (NIAH) | **1,450 tok/s** | 125 W | ladder rung: median of 3 reps (1,447–1,453) after 1 warm-up, NIAH prose prompt 32,837 tok (needle 50 %), cold prompt; `tools/bench/prefill_long.py` on main `6d99346`; the curve below — 1,433 on the 2026-12-25 build, 1,136 before the merge |
| Flash-Next 177B, UD-Q4_K_XL — decode   | **31.2 tok/s**  | 150 W | matched A/B, 2026-12-05                                    |
| Flash-Next 177B — prefill, 3.8–4.0 K   | **538.7 tok/s** | 150 W | 229.8 tok/s at 1.2–1.5 K                                   |
| Nemotron Cascade 3 30B-A3B, Q4_K_M — decode (G7 protocol) | **61.9 tok/s** | 125 W | branch `c3/geometry` @ `06ceab2` (`c3_serve`, binary `6141366…`; chunk-64 prompt path, grouped-MoE p4, SoA expert rows, device-resident decode step, attention v3 prompt + v2 decode, MoE v2 decode); G7: temp 0.8 seed 1, 128 new tokens, 5 rounds, 3 prompts, 15 requests, per-prompt mean of medians (greedy 64-tok step 75.4 tok/s on the same binary; host sampling ~3.8 ms/token); no MTP; gates partial (`t_caa820ae` done; 512K deferral holder `t_6bc6f22e`) |
| Nemotron Cascade 3 30B-A3B, Q4_K_M — greedy decode, DFlash2 spec (default) | **88.5–95.4 tok/s** ocean (plain 71.5–74.3), **94.3** p32, **97.4–104.9** gen300g96 | 125 W | branch `c3/geometry` (`c3_serve` binary `208caa7f…`); DFlash2 drafter auto-discovered, spec ON by default for greedy (`FNX_C3_SPEC=0` off); verify batches (T=2..8) use weight-shared bitwise-equal dense/shared-expert/logits kernels (bench bitwise=yes all shapes; T=8 dense up to 1.8x, verify 73->57-60 ms); adaptive fallback to plain greedy (severe 3 zero-accept rounds, marginal <25% with accepted>0 at r2, <40% from r4); tokens identical to plain on ocean/p8/p32/gen300/gen300g96/diag/4k; GSM8K-40 md5 `ad55849c…` unchanged; receipt `ref/card_greedy_fast_receipt.md` |
| Nemotron Cascade 3 30B-A3B, Q4_K_M — 4K needle prompt read | **7.35 s** (576.4 tok/s) | 125 W | branch `c3/geometry` @ `a90c9dd` (`c3_serve` binary `1312f317…`; chunk-256 prompt path, pipelined P4/8/12/16 grouped MoE, 32x32-tile prompt GEMM with fast K-quant fill, 2-rows/warp attention v4, parallel mamba conv + pipelined scan, threaded host partial add, pinned xh upload); 4,239-token prompt, answer `crimson-heron-4821` matches the llama.cpp oracle; 15.61 s on `06ceab2` |
| Nemotron Cascade 3 30B-A3B, Q4_K_M — 16k prompt (NIAH) | **529.2 tok/s** | 125 W | ladder rung: median of 3 reps (441.9–442.4) after 1 warm-up, NIAH prose 16,458 tok (needle 50 %), cold prompt; `tools/bench/prefill_long.py` on branch `c3/geometry` @ `a90c9dd` (binary `1312f317…`; 502.3 on `48078f3e`, 442.2 on `14d7f48`, 243.0 on the DFlash2 build, 244.5 on `06ceab2`); median 528.7–530.4, sclk 1146/1116 MHz |
| Nemotron Cascade 3 30B-A3B, Q4_K_M — 32k prompt (NIAH) | **482.5 tok/s** | 125 W | ladder rung: median of 3 reps (399.0–400.1) after 1 warm-up, NIAH prose 32,830 tok (needle 50 %), cold prompt; `tools/bench/prefill_long.py` on branch `c3/geometry` @ `a90c9dd` (binary `1312f317…`; 459.4 on `48078f3e`, 399.0 on `14d7f48`); median 481.9–482.9, sclk 1150/1111 MHz |
| Nemotron Cascade 3 30B-A3B, Q4_K_M — GSM8K / MMLU 500+500 | **208/500** · **239/500** | 125 W | default build @ `c4b9e74`, INT8 KV, greedy (`ref/c3_accuracy.py`, Cascade GGUF vocab); stream md5 `9bb70197…` · `e189d3e5…`; decode path `FNX_C3_PROMPT=0`: 212/500 · 242/500 (md5 `49f7a5de…` · `b629971a…`); 1,000 requests in 2,764 s / 3,002 s; **75 W cell not run** (cap needs root) |

### Standard numbers (125 W, 512K depth)

Ken's standard cell set (2026-12-26): **125 W per card, 512K context depth** (`--max-context 526592`, INT8 KV,
`ENGINE_ENV` default), on main `99ab7bf` / binary `c7cff286…`:

| cell | MI-Scream, 2× MI-25 (125 W) | Scream-P100, 2× P100 (125 W) — cross-machine, not paired |
|---|---:|---|
| 16K prefill read — NIAH cold prompt | **1,461.8 tok/s** (1,452.4–1,466.6, n=3) | — (P100 publishes a 36k read, not a 16K cell) |
| 32K prefill read — NIAH cold prompt | **1,447.5 tok/s** (1,429.6–1,449.4, n=3) | 1,718 `strata-split-2` · 2,067 `q4e`, reading a 36k prompt |
| decode at 512K context depth | **85.3 tok/s** greedy128 (acc 67.4 %, 3.46 tok/round) · **58.4 tok/s** sampled128 (acc 61.4 %, 1.73 tok/round) | at 529k tokens: read 1,415 / write 113.8 (`q4e`) · 1,200 / 95.4 (`strata-split-2`) |
| 512K prefill read (optional) | **1,026.8 tok/s** (1,004.9–1,028.8, n=3) | — |

The P100 figures are quoted from Scream-P100's `README.md` at `5800bb7` (2026-12-23, 2× Tesla P100 16 GB, 125 W a
card, UD-Q4_K_XL): writing 153.0 (`q4e`) / 151.5 (`strata-split-2`), a 36k read 2,067 / 1,718, and 529k read/write
1,415 / 113.8 and 1,200 / 95.4. The comparison is cross-machine and not paired — their read cells are a 36k prompt
and a continued read at depth in one conversation, not these cold-prompt cells. State and exact commands for the
MI-Scream cells: `docs/PREFILL-MEASUREMENT.md` § *The standard cells*.

The original gfx900 port (bicktwister) reported 26–27 tok/s writing and ~368 tok/s prefill at a **120 W** cap on
their machine; the rows above are the 2026-12-05 matched A/B at **150 W** and the Qwen4 work at **125 W**.
The two Qwen4 rows are the 2026-12-24 re-measure on `main` (binary `89062b90…`, `tools/bench/perf.sh`, 125/125 W,
INT8 KV): G7 decode 92.41 tok/s mean of the three prompt medians (95.30 / 96.62 / 85.30; pooled median 95.30,
n=15); prefill medians 193.9 (100 tok), 1,085.0 (1k), 1,132.0 (4k, filler text) tok/s. The bench's recorded
references are 92.54 / 182.6 / 1,092.3 / 1,142.7.
The 2026-12-25 prefill merge (six prompt-path changes: vectorised hc prep/mix and a rocBLAS solution for the hc
down GEMM, SP via ring gather, attention PA_BATCH 256, rocBLAS solutions for qkvz/out/wo, gdn grid order and
square-sum move) leaves the 100 / 1k / 4k filler cells flat (125 W cell, mid-merge build: 92.58 decode mean, 1,133.0
tok/s at 4k) and lifts the long-prompt path: one 16,384-row prompt chunk 13,438 → 10,814 ms, a 32k prompt
1,136 → 1,433 tok/s (medians of 3 reps, `tools/bench/prefill_long.py`, 125/125 W; the new bench env alone takes
the old binary to 1,262).
Throughput is always quoted with the power cap it was measured at; on these cards the two are not separable.

### Prefill measurement protocol

The prefill rows name the prompt, length, reps and cap because all three move the number: the 4k **filler** cell
(`perf.py`, legacy) reads 1,132 tok/s and the 4k **NIAH prose** cell reads 1,258 tok/s (+11 %) on the same cards
and build family, and within NIAH 4k → 32k is +15 % more (1,255 → 1,450 on the 2026-12-26 ladder below). Both are
cold prompts of their length (empty conversation, `reused=0`), not a continued prefill at depth. The protocol is
[`docs/PREFILL-MEASUREMENT.md`](docs/PREFILL-MEASUREMENT.md): NIAH prose is the standard prompt; one warm-up rep
is discarded before 3 counted reps per length (rep 0 was fastest in all four 2026-12-25 NIAH cells, slowest in
the filler 4k cell); each point quotes cap read at start, sclk and power over its prompt window, VRAM used, INT8
KV, the effective `FNX_*` env, `reused=0`, binary sha256 and git head; before → after claims are same-session
paired A/B. The 2026-12-25 NIAH cells were measured under the older rule (no warm-up dropped, n=3, binary
`77114565…`) and their records say so; the ladder under the new rule is the 2026-12-26 run below.

The **125 W NIAH ladder** (main `6d99346`, binary `c7cff286…`, 125/125 W, one engine load per rung with
`--max-context` = L + 2304, 1 warm-up + 3 counted reps per length): 4k 1,255 · 16k **1,465** · 32k 1,450 ·
65k 1,419 · 98k 1,385 · 131k 1,360 · 262k 1,246 · 524k 1,027 tok/s. The peak is at 16k; from 16k to 131k the
cost per row is linear in context (0.675 ms/row + 0.46 ns per context token) and the clock is flat at
1,125–1,134 / 1,088–1,090 MHz; at 262k the K/V pool first lends expert slots (35, 0.04 GiB a card) and at 524k it
lends 1,751 slots (1.88 GiB a card), the one rung that sits above that line (0.980 vs 0.918 ms/row). A 524k prompt
therefore reads ~30 % below the 16k peak at 125 W. Record: `queries/mi-scream-prefill-ladder-2026-12-26.md`.

**Supported models on `main` are three:** Qwen4-35B-A3B (`Q35=1`), Qwen3.8 Flash-Next (`Q35=0`) and Nemotron Cascade 3
30B-A3B (`C3=1`). The 27B
geometry is **un-supported**: the code is still in the tree and still builds, but nothing here builds, tests or
measures it, and the row-split geometry has never been validated at its widths — `engine/src/model.hpp` says so
at the 27B branch.

**Nemotron Cascade 3 30B-A3B** (`C3=1`, `nemotron_h_moe`, the geometry `FNX_C3`) — merged into `main` on 2026-12-31
(merge commit `294955a` from branch `c3/geometry` @ `011ad23`): engine, component kernel gates, NIAH 4K/16K/32K PASS,
prefill rounds 1–4 (16K **529.2** / 32K **482.5** tok/s, 4K needle 7.35 s, filler 459/582/578, G7 60.93), greedy decode
with DFlash2 speculative default (ocean **95.4** ts 74.3 plain, p32 94.3, gen300g96 **104.9** at 100 % acceptance;
tokens identical to plain greedy on all gates), and the 500+500 GSM8K/MMLU gate (208/500 · 239/500 at 125 W) are
measured; the 512K NIAH / 512K depth decode cell is deferred (`t_6bc6f22e`) and the 75 W cap was waived by Ken (the gate
ran at 125 W). Merged-tree gate: tokens equal to branch d3f on ocean/gen300g96/4k, GSM8K-40 md5 `ad55849c…`
(`ref/c3_merged_gate.log`, binary `0b023386…`). See
[`docs/NOTES_NEMOTRON_CASCADE_3_30B_A3B_GFX900.md`](docs/NOTES_NEMOTRON_CASCADE_3_30B_A3B_GFX900.md).

## Status

- **gfx900 (MI-25): verified.** Two MI-25 16 GB, TheRock ROCm 10.3, on PER720.
- **gfx906 (MI-50): planned.** Same wave64 family; the next target.
- **Experimental.** Tested on one machine. Every AMD-specific change is behind `FNX_HIP`; the CUDA/P100 build is unchanged.

## Why MI-Scream

MI-25 and MI-50 are 16/32 GB HBM2 cards with 484/1024 GB/s of bandwidth that ROCm's official support has largely
left behind. Scream's split engine keeps the experts resident and splits every layer across the cards, which is
what lets a 35B MoE fit and run at these rates.

On Qwen4 the MI-25 pair decodes at **0.636x** the P100's rate at 125 W (92.4 vs 145.2 tok/s). The HBM ratio is
**0.661x** (484 vs 732 GB/s), so the pair now sits at **96 % of its bandwidth line** — what remains is kernel
shape, not hardware. The kernel trace that found the slack, taken on the 79.3 tok/s build (81.1 traced / 79.3
unprofiled):

| family | share | what it is |
|---|---:|---|
| `k_hc` | 30.2 % | hyper-connections (a wave64 kernel redesign) |
| `k_q8s` | 29.7 % | Q8_0 dense matvecs |
| `k_moe_rows_w` | 11.6 % | expert rows (`FNX_ROWS_W`) |
| `k_ring` | 6.9 % | cross-card sum through pinned host |
| `k_router_route` | 5.1 % | top-8 selection |

The `k_hc` re-partition is the measured proof: `H_RG` 2→4, `H_TPRU` 16→8, a **320-thread block** (84 VGPRs with
116 B/lane spilled at 544 threads; 128 VGPRs and zero spill at 320) takes the kernel from **111.0 to 61.8 µs at
T=3** (−44 %: `hc_bench`, 400 calls, 125 W, measured 2026-12-10). The exact-sum `ssp` then gave that back: it was
one serial FP64 chain per slice, so the same kernel measured **127.6 µs** and decode sat at 79.65 against 90.83
for the float-`ssp` variant — the exact sum cost 12.3 % of decode.

That is closed now, by shape rather than by giving up the exactness. The reduction is one warp per row: 32 lanes
over fixed contiguous blocks of the slice, then a five-step double tree — the same terms, the same exact sum, a
different association, so no bit moves. `k_hc` measures **66.4 µs at T=3** and decode reads **92.4 tok/s**, and
the gates are identity rather than a re-baseline: every checksum identical at T=1..16, and identical token streams
on 100-item GSM8K and MMLU slices. Prefill is unchanged by it, as a per-token reduction should be.

Do not confuse that with the widely quoted "**+16.5 %, 92.4 tok/s**", which belongs to the float-`ssp` build
(`8200820e…`) and re-baselines the token stream; the shipped engine's own figure is the decode row above.

The Q8_0 dense path is the next lever — the largest kernel family in the decode window (33 % on the post-`ssp`
build; [`docs/gfx900-profiling.md`](docs/gfx900-profiling.md) §8) — but not through a hardware int8 dot: gfx900
has **no dot-product instruction** (`__builtin_amdgcn_sdot4` refuses to compile for gfx900; `strata_hip.h`
takes the four-multiply path, emitted as `v_mul_i32_i24_sdwa`), and the compile-time tiling choices were
measured null ([`docs/NOTES_Q8S_TUNING.md`](docs/NOTES_Q8S_TUNING.md)): the two hot variants sit near 60 % of
the bandwidth line because of a ~15 µs fixed cost per call, not their tiling. Prefill is
clock-bound at the cap (1,521 → 1,109 tok/s for a 150 → 125 W cut, at 1,280–1,310 MHz of 1,500), so prompt work is
kernel shape and clocks, not bandwidth.

The ceiling is HBM bandwidth; the pair now sits at 96 % of that line, and what remains of the gap is kernel work,
not a hardware wall.

## Correctness

The engine is scored against the **dataset key**, not against another engine's answers, on the full 500-item
GSM8K and 500-item MMLU sets:

| Qwen4-35B-A3B, UD-Q4_K_XL | KV | GSM8K | MMLU |
|---|---|---|---|
| MI-Scream, 320-thread `k_hc` + exact-sum `ssp` | INT8 | 398/500 (79.6 %) | 408/500 (81.6 %) |
| MI-Scream, pre-merge `k_hc` + float `ssp` (previous) | INT8 | 409/500 (81.8 %) | 406/500 (81.2 %) |
| llama.cpp, same cards, same quant | F16 | 420/500 (84.0 %) | 410/500 (82.0 %) |

The KV column is not decoration: llama.cpp scores differently under the two cache types, and the row above
is its F16-cache arm. Its q8_0-cache arm scores 424/500 (84.8 %) GSM8K and 404/500 (80.8 %) MMLU — better on
one set, worse on the other. The full grid, every engine and both llama.cpp cache types, is the wiki page
`queries/mi-scream-release-2026-12-07`.

The shipped row above was re-measured on 2026-12-12 with the released binary (`2a056506…`) and reproduced both
stream gates exactly — `e4109927…` on GSM8K and `69bd3744…` on MMLU — so the scores are the same measurement
rather than a second estimate of it. On 2026-12-24 the same 500 + 500 were run on the merged `main` (binary
`89062b90…`) and reproduced both scores and both gates again: 398/500 `e4109927…`, 408/500 `69bd3744…`.
The 2026-12-25 prefill merge moves bits once more (the gdn square-sum reorder); a 75 W gate read 398/500 GSM8K
and 407/500 MMLU (stream md5s `9a3961…` / `3eee5c…`).

The two MI-Scream rows differ only in the `ssp` reduction: the shipped build sums it exactly in double, so the
value is the correctly-rounded one and does not move with block size or codegen, where the float warp-tree sum
it replaces was both codegen-fragile and arbitrary. The GSM8K shift that comes with that is a changed float
trajectory, not a change in the kernel's function — the fp64 reference certifies `k_hc` at every window width,
and the divergence from llama.cpp is the same quantization step either way.

The engine's answers diverge from llama.cpp by about a quantization step (Q4→Q8 moves ~5 % of MMLU answers; the
engine moves ~4–6 %), and the divergence does not shrink at Q8_0 — it is intrinsic to the kernels, not an
interaction with the coarse weights. The harness lives in [`tests/`](tests/).

## Reproducing these numbers

[`tools/bench/`](tools/bench/) holds the instruments, all driving the engine directly through its `GEN`/`DONE`
stdin protocol:

| script | what it does | time |
|---|---|---|
| `smoke.sh --exe <bin>` | one load, one greedy answer; `--hc-bench <path>` adds the `k_hc` checksums at T=1..3 | ~2 min |
| `perf.sh --exe <bin>` | G7 generation (15 requests, temp 0.8 seed 1, 128 tokens) and prefill at 100 / 1k / 4k | ~5 min |
| `prefill_long.py --exe <bin> [--lengths 4096,16384,32768] [--warmup 1] [--reps 3]` | the prefill cell: the NIAH prose prompt (needle 50 %; 4,167 tok at 4k, 32,837 tok at 32k), a length ladder in one engine load, 1 warm-up rep discarded + 3 counted reps per length, median + range + n; records caps, sclk, VRAM, env, `reused` | ~6 min at 32k |
| `accuracy.sh --exe <bin> --sets gsm8k,mmlu` | the 500-item sets, scored against the dataset key | ~65 min |
| `sanity.sh --exe <bin>` | the guarded short accuracy sanity (20+20 gsm8k+mmlu on one load, replaces the 50+50 short check); checks the engine binary (path, sha256) and the GGUF (path, arch, size, fingerprint) against its `EXPECT_*` pins and exits 3 on a mismatch | ~2 min |
| `llamacpp_crossref.sh` | the llama.cpp cross-reference for the same 500+500 sets: same prompts, `max_new`, extraction and dataset keys through `llama-server`'s raw `/completion` (temperature 0), with the same engine/model `EXPECT_*` pins (`--server-args` sets the placement; F16 KV by default — KV type is part of the number) | one load |
| `trace.sh --exe <bin>` | kernel time by family through `rocprofv3` (`--window-ms` restricts to the last N ms of dispatch, `--from-db` re-aggregates a finished trace); writes a `report.html` — see [`docs/gfx900-profiling.md`](docs/gfx900-profiling.md) | one load |
| `niah.py --exe <bin> --lengths 131072,262144,524288 --depths 0,20,50,80,100 [--hop 1\|3]` | needle-in-a-haystack retrieval at depth, scored on the returned token ids — see [`docs/NIAH-LONG-CONTEXT.md`](docs/NIAH-LONG-CONTEXT.md) | one load per length |

`trace.sh` needs a binary that carries the `FNX_EXIT_CLEAN` gate — every build from this tree has it — and
sets the switch itself; the shipped default exit is still `std::_Exit`, which skips the profiler's finalisers.
Each engine load reads the whole model from disk unless `FNX_KEEP_PAGE_CACHE=1` ([`docs/SWITCHES.md`](docs/SWITCHES.md),
off by default) keeps its pages in RAM: 116 s cold to 52–54 s warm on PER720 (18.1 GB from the page cache).

Each prints the current cap and draw and asks before running. `--yes` skips the question, not the reading.
Numbers print beside their references and nothing is adjudicated — a differing value is information, and a
script exits non-zero only when the instrument could not run.

The two stream md5s are identity gates rather than benchmarks: a re-run of the same build, model and KV type
proves itself instead of being trusted, and a change to either should appear as a diff in the script. Results
land in `results/` (gitignored), one directory per engine/quant/KV cell, each carrying the manifest that
produced it.

## Build

TheRock ROCm 10.3 (or any ROCm 7.x; see [`hip-gfx900/README-gfx900.md`](hip-gfx900/README-gfx900.md)):

```sh
# Qwen4-35B-A3B geometry (FNX_Q35=1)
Q35=1 bash build.sh
# -> build-gfx900-q35/mi-scream

# Flash-Next geometry (default)
bash build.sh
# -> build-gfx900/mi-scream

# Nemotron Cascade 3 30B-A3B geometry (FNX_C3=1; host loader check first)
C3=1 bash build.sh
bash engine/tools/build-c3-serve.sh
# -> build-gfx900-c3/c3_load_check, build-gfx900-c3/c3_serve
```

The Strata and llama.cpp headers are vendored in `third_party/`; a clone is all you need to build.

One geometry per binary (`engine/src/model.hpp`). The CUDA/P100 path (the `CMakeLists.txt`, `cmake`) still builds
`mi-scream-{2,3,4}` for 2/3/4 cards; it is upstream's and is not the gfx900 path.

**Working on the engine?** [`docs/NOTES.md`](docs/NOTES.md) is the engineer's notebook — the invariants that cost
a build when broken, what "verified" means here, the dead ends, and the harness quirks. It is split per model and
per GPU: [`docs/NOTES_QWEN4_35B_A3B_GFX900.md`](docs/NOTES_QWEN4_35B_A3B_GFX900.md),
[`docs/NOTES_QWEN3_8_FLASH_NEXT_177B_GFX900.md`](docs/NOTES_QWEN3_8_FLASH_NEXT_177B_GFX900.md) and
[`docs/NOTES_NEMOTRON_CASCADE_3_30B_A3B_GFX900.md`](docs/NOTES_NEMOTRON_CASCADE_3_30B_A3B_GFX900.md).
Every `FNX_*` switch is in [`docs/SWITCHES.md`](docs/SWITCHES.md), a first run in
[`docs/GUIDE.md`](docs/GUIDE.md), the prefill measurement protocol in
[`docs/PREFILL-MEASUREMENT.md`](docs/PREFILL-MEASUREMENT.md), the Q8_0 tiling null in
[`docs/NOTES_Q8S_TUNING.md`](docs/NOTES_Q8S_TUNING.md), the long-context retrieval ladder in
[`docs/NIAH-LONG-CONTEXT.md`](docs/NIAH-LONG-CONTEXT.md).

## Lineage

Strata v0.2.10's `src/split/` → sFNX (John Fink) → [Scream-P100](https://github.com/Megla123/Scream-P100) (Megla123,
the Tesla P100 port) → [Scream-GFX900](https://github.com/bicktwister/Scream-GFX900) (bicktwister, the gfx900/MI25
port) → **MI-Scream** (the Qwen4-35B-A3B and gfx906 work, and the correctness harness). MIT throughout; see
[`NOTICE.md`](NOTICE.md), [`LINEAGE.md`](LINEAGE.md), and [`docs/PROVENANCE.md`](docs/PROVENANCE.md).

And thank you to everyone else this builds on — llama.cpp and ggml, AMD and the TheRock ROCm stack, the model
authors, and the people whose ideas are in these kernels. See [`CREDITS.md`](CREDITS.md).

## Contributing

Pull requests are not being accepted yet — please open an [issue](https://github.com/ken2425pm/mi-scream/issues)
instead. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Not affiliated with AMD

MI-Scream is an independent project. "Radeon Instinct", "MI-25" and "MI-50" are AMD trademarks, used here only to
say what the software runs on.
