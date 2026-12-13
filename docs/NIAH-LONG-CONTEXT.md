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

50 independent facts, each with its own answer, planted at 1%, 3%, 5% … 99% of the document
(~2% apart), asked for in one list. One repetition per rung; `seed=0, temperature=0`.

| rung | retrieved | prompt tok | missed at depth |
|---|---|---|---|
| 131,072 | **50/50** | 132,233 | — |
| 262,144 | **49/50** | 263,296 | 63% |
| 524,288 | **49/50** | 525,443 | 41% |
| 786,432 | **45/50** | 783,477 | 1%, 11%, 35%, 45%, 69% |
| 1,048,576 | **DNR** | — | not attempted |

Retrieval is exact to 128K, loses one needle in fifty at 256K and again at 512K, then drops to 90%
at 768K. **The loss is not linear in context — it is flat, then a step at the top rung.**

A miss is genuine absence, not transcription error: the missing code's 4-digit prefix appears
nowhere in the output (139–151 codes emitted per answer). Misses are **not** confined to the middle
of the document, and the deepest needles (85%, 95%) were retrieved.

### Reproduction of the ladder

Two separate runs of the 50-needle ladder were made, both on the same binary and configuration:

- **524,288 was measured twice** (16:27 and 16:55) and returned **49/50 both times**, missing the
  same needle at 41%.
- **262,144** was attempted twice: the first attempt failed to instantiate (`ERR instantiate: out of
  memory`, a VRAM teardown race against the previous load), and the successful re-run gave 49/50.
  So it carries one usable measurement, not two.
- 131,072 and 786,432 were run once each; 8,192 twice, 50/50 both times.

Because `seed=0, temperature=0` is deterministic, agreement across runs confirms the harness is
**repeatable** — it does not add statistical weight. A second independent *sample* needs a different
seed (different codes and labels at the same positions), which this series does not have.

## Results — fewer needles

| needles | 128K | 256K | 512K | 768K |
|---|---|---|---|---|
| 1 (depth sweep 0/20/50/80/100%) | PASS | PASS | PASS | **5/5 PASS, flat** |
| 5 | 5/5 | 5/5 | 5/5 | 5/5 |

At one needle the 768K row is flat across all five depths — no "lost in the middle" at k=1. A
dropout rate only appears once the model has to find and keep fifty things at once.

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

- **One draw per rung.** k/N is a sample, not a rate; with `seed=0, temperature=0` a rerun
  reproduces the identical output. At 50 needles this was judged sufficient. At small needle counts
  a single draw cannot separate positional susceptibility from per-fact luck.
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
