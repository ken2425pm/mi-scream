# Prefill measurement protocol

What a MI-Scream prefill number is, what must be reported with it, and the rule for quoting one.
This page is the standard; `tools/bench/prefill_long.py` implements it and writes the state into
each `manifest.json`. The 2026-12-25 headline review is why it exists.

## How to quote prefill (the short rule)

A prefill number is only a measurement if this sentence can be completed from its receipt:

> **N tok/s** — prompt: `<niah|filler>`, length `<L>` tok, cell: `<cold prompt of length L | continued prefill at depth L>`,
> n = `<counted reps>` median (range `<min>`–`<max>`), cap `<125>/<125>` W read at start,
> sclk `<median>` MHz, KV `<INT8>`, binary `<sha256>`, git `<head>`, run `<dir>`.

- Name the prompt family. **`niah` (prose) is the standard** for every prefill cell; **`filler` is
  the legacy cell** and must be labelled so.
- Name the cell: a **cold prompt of length L** (empty conversation, `reused=0`) is not a
  **continued prefill at depth L**.
- Report median, range and **n** from the counted reps; say how many warm-up reps were discarded.
- Never compare across prompt families, and **never compare a number from one session against
  another session's number** for a before → after claim — run a same-session paired A/B.
- A ladder is one session's cells on one binary at one cap: either one load with `prefill_long.py --lengths a,b,c`
  (one `--max-context` = max(lengths) + 2304 for every rung) or one load per rung with `--lengths L`
  (`--max-context` = L + 2304 — the engine sizes the K/V pool's own pages to the load's context, which is what the
  2026-12-26 ladder did). Points from different sessions or builds (the 2026-12-25 4k and 32k cells) are a pair, not
  a ladder.

## The standard cells (125 W, 512K depth)

The cell set a MI-Scream number is quoted in beside a Scream-P100 one, fixed by Ken on 2026-12-26:
**125 W per card, 512K context depth, 16K prefill read, 32K prefill read.**

- **512K context depth** means every cell runs at `--max-context 526592` (524,288 + 1,024 + 1,280 = 512K + the
  2,304 reserve the ladder uses), INT8 KV, `ENGINE_ENV` default, `power1_cap` read at start = 125/125 W. The
  16K and 32K reads are **cold prompts of their length at that configuration** — not continued prefill at depth.
- Measured 2026-12-26 on main `99ab7bf`, binary `c7cff286…` (built from main `ad72cfa`; `engine/` and
  `build.sh` are identical in `ad72cfa`, `6d99346` and `99ab7bf` — the commits after `ad72cfa` touch docs and
  `tools/bench` only).

| cell | value (median, range, n) | state / receipt |
|---|---|---|
| 16K prefill read | **1,461.8 tok/s** (1,452.4–1,466.6, n=3; 1 warm-up 1,202.9 discarded) | 16,457-tok NIAH cold prompt; sclk 1,141 / 1,093 MHz; power 127 / 127 W; `results/prefill-long/miscream__UD-Q4_K_XL__INT8__125W/20261226T155756Z` |
| 32K prefill read | **1,447.5 tok/s** (1,429.6–1,449.4, n=3; warm-up 1,456.2) | 32,837-tok prompt; sclk 1,128 / 1,090.5 MHz; power 128 / 127 W; same receipt |
| decode at 512K depth | **long_greedy128 85.3 tok/s** (acc 67.4 %, 3.46 tok/round, 37 rounds) · **long_sampled128 58.4 tok/s** (acc 61.4 %, 1.73 tok/round, 74 rounds) | depth-probe rung 524,288 (cold prompt 524,354 tok, `--max-context` 526,592); sclk medians 1,123 / 1,090 MHz and power 127 / 127 W over the read (2 s hwmon sampler, n=244); `std-20261226-clean/runs/std-524k-clean/summary.jsonl` |
| 512K prefill read (optional) | **1,026.8 tok/s** (1,004.9–1,028.8, n=3) | ladder rung 524,288 (524,361 tok), same `--max-context 526592` config: `20261226T085815Z` (its manifest records git head `6d99346`, same exe sha); the depth rung's first read in its load hit 1,067.5, in line with that rung's warm-up read (1,073.2) |

Exact commands (both under `gpu-lease`, in a detached `systemd-run --user --collect -p MemoryMax=140G` unit):

```sh
# 16K and 32K prefill reads — one engine load, both rungs, at the 512K-configured max-context.
# These receipts ran this argv through ladder_shim.py (calls prefill_long.py's main() and tees the
# engine stderr so the FNX_ARENA lines survive); plain prefill_long.py gives the same receipt
# without the arena sidecar.
LADDER_OUT=<dir> python3 /media/ken/data/scratch/mi-scream-prefill/ladder_shim.py --exe <abs binary> \
    --lengths 16384,32768 --max-context 526592 --warmup 1 --reps 3 --yes
# decode at 512K depth — depth_probe sizes max-context = rung + 2,048 + 256 = 526,592
python3 /media/ken/data/scratch/mi-scream-depth-20261223/depth_probe.py \
    --tag std-524k-clean --legacy-question --lengths 524288 --exe <abs binary> --outdir <dir>
```

What the 512K configuration does to the two reads: the K/V pool's own pages are sized for the configured
context — 1,157 pages (222,144 positions), up to 4,611 (885,312) — against 177 pages at the 16k rung's
`L + 2304` load and 329 at 32k, so the VRAM peak is 16,349–16,350 MiB (7.9 MiB idle before/after) instead of
15,355 / 15,474. For a 16k or 32k prompt the pool does not grow and lends **no** expert slots, and the reads
sit −0.2 % from the `L + 2304` ladder rungs (16k 1,464.8 → 1,461.8; 32k 1,449.9 → 1,447.5) — same binary and
cap but a different session and load, so a comparison, not a paired A/B. Both stay labelled (ladder rung =
`L + 2304`; standard = 512K-configured).

Decode varies with draft acceptance and tokens per round, so quote `accept_pct` and `tokens_per_window`
beside it (both are in the probe's `summary.jsonl` rows). `long_greedy16` runs only 10 rounds and read 51.2
in the clean pass (58.2 in the first pass, discarded for the cap window; 85.0 pre-merge); not a standard cell.
`long_sampled128b` (the repeat) read 64.7 tok/s (acc 62.0 %, 1.94 tok/round, 66 rounds) and `short_sampled128`
(the 8-token control) 95.3 tok/s. Pre-merge reference (89062b90, 2026-12-23): sampled 58.0 / greedy16 85.0 /
greedy128 75.7 / sampled repeat 66.7 — cross-session, not paired, and the generated tokens differ.

Scream-P100's published Qwen4-35B-A3B figures, quoted for the cross-machine reference only (Scream-P100
`README.md` at `5800bb7`, 2026-12-23, 2× Tesla P100 16 GB, 125 W a card, UD-Q4_K_XL): q4e 153.0 tok/s writing /
2,067 reading a 36k prompt, and at 529k tokens 1,415 reading / 113.8 writing; strata-split-2 151.5 / 1,718, and
at 529k 1,200 / 95.4. **Not paired**: their read cells are a 36k prompt and a continued read at depth in one
conversation, on a different machine, not these cold-prompt cells.

## 1. What the quantity is

Prompt-processing throughput = `prompt_tokens × 1000 / prompt_ms`, both read from the engine's
`DONE` line (`common.py` parses it). It is the wall clock of `Session::read()` — embed/upload, all
prompt kernels, cache bookkeeping and any mid-read checkpoint save. It is **not** decode throughput
and **not** first-token latency. Both MI-25 cards, INT8 KV (`FNX_KV8=1`), `ENGINE_ENV` from
`tools/bench/common.py` unless overridden.

Prefill is clock-bound at the cap on these cards (1,521 → 1,109 tok/s for a 150 → 125 W cut), so
the cap and the delivered clock are part of the number, not context around it.

## 2. Prompt families

One family across lengths, NIAH prose, is the standard:

- **`niah`** — `niah.py`'s haystack (real Project Gutenberg prose, pinned by sha256), one needle
  planted at `--depth` percent (50 % default), the question at the end, the depth probe's
  `--legacy-question` seed (`random.Random(seed*1000003 + L*101 + int(depth))`). Measured by
  `tools/bench/prefill_long.py`.
- **`filler`** — `perf.py`'s repeated sentence at 100 / 1,000 / 4,000 tokens. This is the
  **legacy** cell. The prompt text moves the rate: at 4k tokens the filler cell reads 1,132 tok/s
  and the NIAH cell 1,258 tok/s (+11 %), same card, same build family, same cap.

Never quote a filler number beside a NIAH number without saying the prompt differs. A headline
that compares `4k filler` with `32k NIAH` mixes two effects — prompt content (+11 % at 4k) and
length/amortisation (+14 % from 4k to 32k within NIAH) — and must not be written as one gain.

## 3. The cell: cold prompt vs continued prefill at depth

- **Cold prompt of length L** — an empty conversation and a fresh prompt of L tokens. Every
  request carries a unique tag (`run r of n`), so the engine reports `reused=0`; the manifest's
  `counted.reused_all_zero` asserts it. All prefill headline cells are this cell.
- **Continued prefill at depth L** — a conversation that already holds L tokens and is extended
  further. The cost per token is different: `sel` grows with context (205 ms on the first
  16,384-row chunk of a 32k prompt and 469 ms on the second, against 23 ms for the 4,159-row 4k
  pass, `fnx prof` lines of `land6` / `prof4k`), and with `FNX_ARENA=1` the K/V pages borrow
  expert slots as the context grows, so the arena is fuller at depth.

A depth cell is a separate measurement and is labelled as one. Prefill falls as context grows
(the pre-merge depth-probe ladder read 32k 1,175 → 131k 1,114 → 262k 1,030 → 524k 908 tok/s,
binary 89062b90; the 2026-12-26 NIAH ladder on main 6d99346, 125/125 W, reads 4k 1,255 → 16k 1,465 → 32k 1,450 →
65k 1,419 → 98k 1,385 → 131k 1,360 → 262k 1,246 → 524k 1,027 tok/s, and 524k is the rung where the
K/V pool lends 1,751 expert slots — 1.88 GiB a card); never present one point as the curve.

## 4. Reps and the warm-up

`prefill_long.py` runs, per length, `--warmup N` discarded requests and then `--reps R` counted
requests in one engine load (`--warmup 1 --reps 3` by default). It reports the median, range and n
of the counted reps only, and lists the warm-up rows separately.

Why the warm-up is not optional: in all four `prefill_long.py` cells measured on 2026-12-25, rep 0
was the fastest and the rate fell monotonically across the three reps —

| cell (2026-12-25, 125/125 W, binary 77114565 unless noted) | rep 0 | rep 1 | rep 2 | median |
|---|---:|---:|---:|---:|
| 32k NIAH, old build 89062b90 / old bench env | 1,155.3 | 1,135.8 | 1,128.3 | 1,135.8 |
| 32k NIAH, old build 89062b90 / new bench env | 1,283.4 | 1,261.6 | 1,256.2 | 1,261.6 |
| 32k NIAH, main a2a8ea0 | 1,460.9 | 1,433.4 | 1,425.4 | 1,433.4 |
| 4k NIAH, main a2a8ea0 (4,167 tok) | 1,287.3 | 1,225.7 | 1,258.2 | 1,258.2 |

— whereas in the `perf.py` filler 4k cell rep 0 was the slowest (1,104 → 1,160 tok/s). The sign
of the ordering effect depends on the cell, so a 3-rep median with no warm-up is a biased
estimator; discarding one warm-up rep per length is the protocol. The 2026-12-25 cells predate
this rule (`warmup = 0`, n = 3) and their records say so; `--warmup 0` reproduces them.

Run-to-run spread of the same cell is ±2–4 %; a single-stage ~2x doubling transient happens
occasionally in `fnx prof` (`att`, `gdn`, `out`, `qkvz` have all shown it) and such a run is not
quotable — repeat it.

## 5. The state quoted with every point

`prefill_long.py` records all of this in `manifest.json`; quote it with the number:

| field | how it is read | where |
|---|---|---|
| cap at start | `hwmon/power1_cap` on both cards (µW) → W; the confirm gate prints it before the run | `cap_w_at_start`, `state_at_start.cap_w` |
| sclk during the run | `hwmon/freq1_input` (sclk, Hz) sampled every 0.25 s and cut to each prompt window `[t_done - decode_ms - prompt_ms, t_done - decode_ms]`; per-card median | `state_at_start/end.sclk_mhz`, per-row `sclk_mhz`, `counted.sclk_mhz_median` |
| package power | `hwmon/power1_input`, same sampling | per-row `power_w`, `counted.power_w_median` |
| VRAM used / arena borrow | `rocm-smi --showmeminfo vram` at start and end (MiB); `FNX_ARENA=1` lets K/V pages borrow expert slots as context grows | `state_at_start/end.vram_used_mib` |
| KV type | `--kv` → `FNX_KV8` (INT8 = 1) | `kv`, `engine_env.FNX_KV8` |
| engine env | the effective `FNX_*` set the driver ran with (`ENGINE_ENV` + overrides) | `engine_env` |
| cold prompt | `reused` on every counted `DONE` line must be 0 | per-row `reused`, `counted.reused_all_zero` |
| identity | binary sha256, git head and branch | `exe_sha256`, `git_head`, `git_branch` |
| cell and prompt | prompt family, lengths, reps, warm-up, cell | `protocol` |

`pp_dpm_sclk` is the DPM state list with a star, not the delivered clock — do not quote it.
The 125 W sampling recipe is `prefill_clock.py` in the prefill scratch dir; measured at 125/125 W,
a 32k prompt delivers a median sclk of ~1.18 / ~1.13 GHz (1,182 / 1,129 MHz on that sample)
against a 1,500 MHz maximum.

## 6. `references.json` and manifests

- `references.json`: every prefill entry carries `prompt` (`niah` / `filler`) beside `cap_w` and
  `switches`. The `prefill` block is `prompt: "filler"` and `legacy: true`. In `prefill_long`
  the block has `prompt`, `reps`, `warmup`, and each length is an object
  `{"tok_s", "prompt", "prompt_tokens", "note"}`.
- `manifest.json`: `protocol` (cell, prompt family, lengths, reps, warmup, env_set/env_unset),
  `cap_w_at_start`, `state_at_start` / `state_at_end`, `counted` (n, reused_all_zero, sclk and
  power medians), the per-request rows, and `exe_sha256` / `git_head`.

## 7. Same-session paired A/B

For every before → after claim, measure both arms in the same session, on the same cards and
cap, with the binary sha256 and git head recorded for each arm. `prefill_long.py --unset KEY`
is how the old bench environment is reproduced — `common.MiScream.env()` merges `ENGINE_ENV`
over `os.environ`, so a shell `env -u` does nothing. The 2026-12-25 example (125/125 W, one
session): old build 89062b90, old bench env 1,135.8 → same binary, new bench env 1,261.6
(+11.1 %, env only) → main a2a8ea0, new env 1,433.4 (+13.6 %, code). Two sessions' numbers
cannot be subtracted.

## 8. Running the cell

```sh
# the standard: NIAH cold prompt, one ladder in one engine load, 1 warm-up + 3 counted reps per length
python3 tools/bench/prefill_long.py --exe <abs binary> \
    --lengths 4096,16384,32768 --warmup 1 --reps 3 --yes
# reproduce the 2026-12-25 cells (no warm-up discarded)
python3 tools/bench/prefill_long.py --exe <abs binary> --length 32768 --warmup 0 --reps 3 --yes
# legacy filler ladder (perf.py: G7 decode + 100/1k/4k filler prefill)
python3 tools/bench/perf.py --exe <abs binary> --yes
```

Run under `gpu-lease` on PER720 (`skill gpu-card-leases`), in a detached
`systemd-run --user --collect -p MemoryMax=140G` unit; receipts land in
`results/prefill-long/<cell>/<UTC>/`.
