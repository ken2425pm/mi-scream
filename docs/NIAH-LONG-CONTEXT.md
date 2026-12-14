# Long-context retrieval on MI-Scream (NIAH) — MI-25 / gfx900

Measured on PER720, 2× AMD Instinct MI-25 (gfx900, 16 GB each), MI-Scream `main` @ `e6fa081`,
exe sha `ffe945339bf9`, Qwen4-35B-A3B-UD-Q4_K_XL, **8-bit K/V (`FNX_KV8=1`)**, **125 W** cap per card,
`FNX_ROWS_W=1 FNX_ROWS_WRB=16 FNX_FOLD=7`.

This document answers one question: **at these depths, does the engine still retrieve the fact it
was given?** Reachability is a precondition; the retrieval score is the result.

## Instrument

`tools/bench/niah.py` drives the engine directly, building every cell's prompt from a real corpus
and scoring the answer by exact code match on the returned token ids.

```
tools/bench/niah.py        the harness (single needle, 3-hop chain, N independent needles)
tools/bench/detok.cpp      id -> text, so a FAIL carries its own output
tools/bench/gguf_meta.py   reads the model's context_length / rope settings from the GGUF header
tools/bench/probe_fmt.py   the prompt-shape probe that settled the answer format
```

Build the decoder once:

```
g++ -O2 -std=c++17 -I<llama.cpp>/include detok.cpp -o detok \
    -L<llama.cpp>/build/bin -lllama -Wl,-rpath,<llama.cpp>/build/bin
```

Corpus: 33 public-domain works (H. Beam Piper), hash-pinned per work and deduplicated — the same
work in two scans looks like more haystack and measures repetition. **1,095,067 tokens** after
boilerplate stripping, counted with the model's own tokenizer.

## Results — 50 needles (multi-key)

Fifty independent facts, each with its own answer, planted at 1%, 3%, 5% … 99% of the document
(~2% apart), asked for in one list. **The same fifty facts are used at every rung** — the generator
is deliberately not seeded on the context length, so a difference between rungs is attributable to
length rather than to a fresh draw of fact difficulty. Answer budget 3,200 tokens (64/needle), 8-bit
K/V, 125 W.

**Scored on the first pass.** The model restarts or scrambles its list at long context, and counting
codes anywhere in the output counts a code recovered on the third retry as a success — which
inflates the score (at 256K that union reads 49/50). The honest measure is the first pass, ended by
the model's own first repetition of a code it has already emitted.

| rung | first pass | of 50 retrieved | in order | union (inflated) |
|---|---|---|---|---|
| 131,072 | 50 codes | **50/50** | 50 | 50/50 |
| 262,144 | 25 codes | **25/50** | 13 | 49/50 |
| 524,288 | 50 codes | **50/50** | 50 | 50/50 |
| 655,360 | 28 codes | **26/50** | 12 | ≥44/50 |
| 786,432 | 26 codes | **26/50** | 3 | ≥46/50 |
| 1,048,576 | — | **DNR** | — | not attempted |

128K and 512K completed all fifty in order. Every other rung stopped enumerating after 25–28 codes
and never recovered the rest. **This is not monotone in context length** — 256K breaks early while
512K completes — so no knee is claimed and no "knee location" should be quoted from these runs.
One draw per rung cannot separate a length effect from instability in the model's list behaviour;
that needs several seeds per rung, which this series does not have.

Fact-level difficulty is visible now that the set is fixed: `8344-IH` is absent at both 256K and
640K. Repeat runs, where made, agreed exactly — 512K completed 50/50 and 640K broke at 28 codes at
both 3,200 and 6,000 tokens of budget. At 768K a 6,000-token budget produced an engine fault
(`ERR window sync: unspecified launch failure`) that did not reproduce at 3,200.

## Results — fewer needles

| needles | 128K | 256K | 512K | 768K |
|---|---|---|---|---|
| 1 (depth sweep 0/20/50/80/100%) | PASS | PASS | PASS | **5/5 PASS, flat** |
| 5 | 5/5 | 5/5 | 5/5 | 5/5 |

At one needle the 768K row is flat across all five depths — no "lost in the middle" at k=1. A
dropout rate only appears once the model has to find and keep fifty things at once.

This table predates the fixed-fact-set change: those runs seeded each rung separately. The effect
measured is robust (a single needle is retrieved at every rung and every depth), but the exact rows
were not re-run under the shared fact set.

## Cost — measured prefill and decode

One needle at 50% depth, one cell per rung. `prompt_ms` / `decode_ms` are the engine's own per-request
timings.

| rung | prompt tok | prefill | prefill wall | decode |
|---|---|---|---|---|
| 131,072 | 131,136 | **1098 tok/s** | 119 s | 75.4 tok/s |
| 262,144 | 262,210 | **1014 tok/s** | 259 s | 46.8 tok/s |
| 524,288 | 524,354 | **893 tok/s** | 587 s | 44.9 tok/s |
| 786,432 | 784,344 | **749 tok/s** | 1,047 s | 27.4 tok/s |

Prefill falls 32% from 128K to 768K; decode falls 64%. At 768K a single question over a full
document costs ~17 minutes of prompt processing before the first token.

## 1M — DNR (Did Not Run)

Not attempted, by operator decision; it carries no quality information either way. Two independent
ceilings sit above 768K:

- **K/V pool** — `--max-context 786432` in `data/profile.json`, bounded by 16 GB of HBM at this
  geometry. At 8-bit KV the pool is already exhausted at the 768K rung.
- **Rotary (RoPE)** — the model declares `context_length = 1048576` (`qwen4exp.rope.freq_base =
  10000000`) and refuses beyond it: `ERR context 1050624 is past the 1048576 the rotary covers`.

The pool binds first, so `FNX_ROPE_SCALE` would not reach 1M on 16 GB cards.

## Limitations

- **One run per rung**, except 512K and 640K which were run at two answer budgets and agreed. One
  fact set is shared across rungs, so length is isolated — but a single seed still cannot separate
  length effects from per-fact difficulty for the rungs that miss.
- **The first pass is the score, and it can end early for reasons other than length.** At 256K,
  640K and 768K the model stopped enumerating after 25–28 codes and restarted; the number of codes in
  that first pass is what is reported, not what it eventually emitted across retries.
- **The model loops its answer** at high needle counts (3–4× the requested list). The answer budget
  is bounded at ~16 tokens per needle, so `finish=length` means "cap hit", not "answer complete".
- **One prompt shape**, the one `probe_fmt.py` settled on: `<document>` wrapper plus a single answer
  cue. Other shapes do not retrieve on this engine at any length.
- **F16 K/V not measured.** The 8-bit series was completed first; INT8-vs-F16 at a fixed rung is
  the open comparison.

## Harness rules that these numbers depend on

1. **Prompt shape decides the result before length does.** A haystack with the question appended and
   no separator makes the model continue the prose. Wrap the document (`<document>` … `</document>`)
   and ask with exactly one cue (`Answer with only the code:`).
2. **Never duplicate the answer cue** — a question that already says "Answer with…" plus a wrapper
   that says it again returns prose.
3. **Key token caches on a hash of the text**, not a `<len>-<depth>` label; otherwise a rewritten
   prompt silently replays the old ids and reproduces the identical wrong answer.
4. **The test must fit strictly inside the served context, answer budget included.** Size for
   haystack + fact block + `max_new`; a 50-needle cell overflowed a context sized for the prompt alone.
5. **A miss never stops the ladder; an instrument failure does.** No scored result (engine error,
   VOID cell) stops the climb; a dropped needle is the measurement.
6. **Report k/N and where the misses landed**, never a bare pass/fail — and never quote a retrieval
   number without its K/V quantisation and power cap.
