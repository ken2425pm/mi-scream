#!/usr/bin/env python3
"""prefill_long.py — cold-prompt prefill throughput over a length ladder, with the protocol recorded.

The NIAH-prose prefill cell: the same prompt the depth probe uses (niah.py haystack, one needle at
--depth percent of the prompt, question at the end; the depth probe's --legacy-question seed). One
request per rep with a unique tag, so no request reuses the conversation cache (`reused=0`); one
engine load serves the whole ladder. Reported, not adjudicated: numbers print beside
references.json and nothing fails for differing.

Protocol (docs/PREFILL-MEASUREMENT.md):
  * prompt family: niah — the standard for every prefill cell. perf.py's 100 / 1k / 4k ladder is
    filler text and stays the legacy cell.
  * cell: "cold prompt of length L" (empty conversation), not "continued prefill at depth".
  * reps: --warmup discarded warm-up requests, then --reps counted reps, per length; the summary
    reports median, range and n of the counted reps only. --warmup 0 reproduces the 2026-12-25 cells.
  * state: caps read at start, sclk and package power sampled every 0.25 s over each prompt
    window, VRAM used at start and end, the effective FNX_* env, binary sha256 and git head —
    all in manifest.json.

  prefill_long.py --exe <path> [--lengths 4096,16384,32768] [--reps 3] [--warmup 1] [--kv INT8] [--yes]
  (--length L is a single-length alias for --lengths L)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import niah  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
TOKENIZER = "/home/ken/llama.cpp/build/bin/llama-tokenize"
DEFAULT_LENGTHS, REPS, WARMUP, DEPTH, SEED = [32768], 3, 1, 50.0, 1
PROMPT_FAMILY = "niah"
CELL = "cold prompt of length L (empty conversation)"


def refs() -> dict:
    p = HERE / "references.json"
    return json.loads(p.read_text()) if p.exists() else {}


def ref_entry(block: dict, length: int):
    """(tok_s, entry dict) for a length from references.json; accepts the old float or an object."""
    v = block.get(str(length))
    if isinstance(v, dict):
        return v.get("tok_s"), v
    if isinstance(v, (int, float)):
        return float(v), {"tok_s": float(v)}
    return None, None


class Eng(C.MiScream):
    """common.MiScream with a settable --max-context (the base class hardcodes 32768)."""

    def __init__(self, exe, model, kv, max_context, extra_env=None):
        super().__init__(exe, model, kv)
        self.max_context = max_context
        self.extra_env = dict(extra_env or {})

    def argv(self):
        a = super().argv()
        a[a.index("--max-context") + 1] = str(self.max_context)
        return a

    def env(self):
        e = super().env()
        for k, v in self.extra_env.items():
            if v is None:
                e.pop(k, None)
            else:
                e[k] = v
        return e


def prompt_ids(L: int, model: str, cache_dir: pathlib.Path, seed: int, depth: float):
    """The depth probe's --legacy-question prompt for this length (depth_probe.py:46-58)."""
    hay = niah.load_haystack(model, cache_dir)
    rng = random.Random(seed * 1000003 + L * 101 + int(depth))
    facts, question, expected = niah.make_case(rng, 1)
    pre = niah.tok_ids(model, "Read the document below, then answer the question at the end.\n\n"
                              "<document>\n", cache_dir, "wrap-pre")
    post = niah.tok_ids(model, "\n</document>\n\nQuestion: " + question +
                        "\nAnswer with only the code:", cache_dir, f"q-{L}-{int(depth)}")
    body, placed = niah.plant(hay[:L], facts, [depth], model, cache_dir, f"{L}-{int(depth)}")
    return pre + body + post, expected, placed


def parse_lengths(a) -> list[int]:
    if a.lengths is not None and a.length is not None:
        raise SystemExit("give --lengths or --length, not both")
    if a.lengths is not None:
        raw = [x.strip() for x in a.lengths.split(",") if x.strip()]
    elif a.length is not None:
        raw = [str(a.length)]
    else:
        raw = [str(x) for x in DEFAULT_LENGTHS]
    try:
        ls = sorted({int(x) for x in raw})
    except ValueError:
        raise SystemExit("--lengths wants comma-separated integers, got %r" % a.lengths)
    if not ls or any(L <= 0 for L in ls):
        raise SystemExit("--lengths must be positive lengths, got %r" % raw)
    return ls


def card_medians(rows: list[dict], key: str) -> list:
    """Per-card median of a per-row list field (e.g. sclk_mhz) across the rows that have it."""
    vals = [r[key] for r in rows if r.get(key)]
    if not vals:
        return []
    nc = min(len(v) for v in vals)
    out = []
    for i in range(nc):
        v = [row[i] for row in vals if len(row) > i and row[i] is not None]
        out.append(round(C.median(v), 1) if v else None)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--kv", default="INT8", choices=C.KV_LABELS)
    ap.add_argument("--lengths", default=None,
                    help="comma-separated ladder, e.g. 4096,16384,32768 (default %s)" % DEFAULT_LENGTHS[0])
    ap.add_argument("--length", type=int, default=None, help="single-length alias for --lengths")
    ap.add_argument("--reps", type=int, default=REPS, help="counted reps per length (default %d)" % REPS)
    ap.add_argument("--warmup", type=int, default=WARMUP,
                    help="warm-up requests discarded per length (default %d; 0 = the old protocol)" % WARMUP)
    ap.add_argument("--depth", type=float, default=DEPTH, help="needle position, percent of the haystack")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--cache", default=str(REPO / "results" / "niah-cache"))
    ap.add_argument("--max-context", type=int, default=None, help="default: max(lengths) + 2304")
    ap.add_argument("--env", action="append", default=[], help="extra engine env KEY=VALUE (after ENGINE_ENV)")
    ap.add_argument("--unset", action="append", default=[], help="drop an ENGINE_ENV key for this run")
    ap.add_argument("--yes", action="store_true", help="skip the proceed question (cap is still printed)")
    a = ap.parse_args()

    lengths = parse_lengths(a)
    if a.reps < 1 or a.warmup < 0:
        raise SystemExit("--reps must be >= 1 and --warmup >= 0")
    max_context = a.max_context or (max(lengths) + 2304)

    cap = C.read_cap()[0] if C.read_cap() else 0
    key = C.cell_key("miscream", a.model, a.kv, cap)
    est = 2 + sum((a.warmup + a.reps) * L / 1100.0 for L in lengths) / 60.0
    if not C.confirm(a.yes, "prefill L=%s x (%d warm-up + %d counted)" % (lengths, a.warmup, a.reps), est):
        return 0
    if not pathlib.Path(a.exe).exists():
        print("missing binary: %s" % a.exe)
        return 2

    state_start = C.read_state()

    cache = pathlib.Path(a.cache)
    prompts = {}
    for L in lengths:
        ids, expected, placed = prompt_ids(L, a.model, cache, a.seed, a.depth)
        prompts[L] = ids
        print("prompt L=%d: %d tok, expected %s, planted %s" % (L, len(ids), expected, placed))

    # one unique tag per request (as perf.py does) so no request reuses an earlier prompt
    # from the conversation cache; warm-up requests are tagged apart and not counted
    reqs, plan = [], []
    for L in lengths:
        ids = prompts[L]
        for w in range(a.warmup):
            tag = C.tokenize("warm-up %d of %d\n" % (w, a.warmup), a.tokenizer, a.model)
            plan.append({"length": L, "rep": -1, "warmup": True, "warmup_index": w + 1,
                         "tag_tokens": len(tag)})
            reqs.append("GEN 1 seed=0 temperature=0 " + ",".join(map(str, tag + ids)))
        for r in range(a.reps):
            tag = C.tokenize("run %d of %d\n" % (r, a.reps), a.tokenizer, a.model)
            plan.append({"length": L, "rep": r, "warmup": False, "warmup_index": 0,
                         "tag_tokens": len(tag)})
            reqs.append("GEN 1 seed=0 temperature=0 " + ",".join(map(str, tag + ids)))

    extra = {}
    for kv in a.env:
        k, _, v = kv.partition("=")
        extra[k] = v
    for k in a.unset:
        extra[k] = None   # marker: drop after the base env is built

    d = C.run_dir("prefill-long", key)
    print("run dir: %s" % d)
    drv = Eng(a.exe, a.model, a.kv, max_context, extra)
    eff_env = {k: v for k, v in sorted(drv.env().items()) if k.startswith("FNX_")}
    try:
        recs, _raw, samples = drv.run_sampled(reqs)
    except RuntimeError as e:
        print("INSTRUMENT FAILED: %s" % e)
        return 2
    state_end = C.read_state()
    if len(recs) < len(reqs):
        print("INSTRUMENT FAILED: %d of %d requests answered" % (len(recs), len(reqs)))
        return 2

    for row, rec in zip(plan, recs):
        row.update(prompt_tokens=rec["prompt_tokens"], prompt_ms=rec["prompt_ms"],
                   rate=rec["prompt_tokens"] / (rec["prompt_ms"] / 1000.0) if rec["prompt_ms"] else 0.0,
                   reused=rec.get("reused", 0))
        t_done = rec.get("t_done")
        if t_done is not None and rec.get("prompt_ms"):
            t_end = t_done - rec.get("decode_ms", 0) / 1000.0
            t_start = t_end - rec["prompt_ms"] / 1000.0
            st = C.window_stats(samples, t_start, t_end)
            row["sclk_mhz"] = st["sclk_mhz"]
            row["power_w"] = st["power_w"]
            row["hw_samples"] = st["samples"]

    rows = plan
    counted = [r for r in rows if not r["warmup"]]
    reused_all_zero = all(r["reused"] == 0 for r in counted)
    sclk_med = card_medians(counted, "sclk_mhz")
    pw_med = card_medians(counted, "power_w")

    summary = ["cell: %s" % key, "exe: %s" % a.exe, "sha256: %s" % C.sha256(a.exe),
               "cap_w at start: %s   (draw at end: %s)" % (state_start["cap_w"],
                                                           ["%.0f" % x for x in C.read_draw()]),
               "state at start: sclk %s MHz, power %s W, vram used %s MiB" % (
                   state_start["sclk_mhz"], state_start["power_w"], state_start["vram_used_mib"]),
               "state at end:   sclk %s MHz, power %s W, vram used %s MiB" % (
                   state_end["sclk_mhz"], state_end["power_w"], state_end["vram_used_mib"]),
               "",
               "prefill_long: NIAH prompt (needle %g %%, legacy-question seed %d), %s; "
               "L=%s; %d warm-up (discarded) + %d counted reps per length" % (
                   a.depth, a.seed, CELL, ", ".join(str(L) for L in lengths), a.warmup, a.reps),
               "  reused=0 on every counted rep: %s" % ("yes" if reused_all_zero else "NO -- PROMPT REUSED?")]

    ref = refs().get("prefill_long", {})
    if ref.get("prompt") and ref["prompt"] != PROMPT_FAMILY:
        summary.append("  reference block is prompt=%s, this script is prompt=%s -- not comparable"
                       % (ref["prompt"], PROMPT_FAMILY))
    medians = {}
    for L in lengths:
        for row in [r for r in rows if r["length"] == L]:
            tag = "warm-up %d" % row["warmup_index"] if row["warmup"] else "rep %d    " % row["rep"]
            line = "  L=%-6d %s  %6d tok  %8.1f ms  %7.1f tok/s  reused %s" % (
                L, tag, row["prompt_tokens"], row["prompt_ms"], row["rate"], row["reused"])
            if row.get("sclk_mhz"):
                line += "  sclk %s MHz" % "/".join(str(x) for x in row["sclk_mhz"])
            print(line); summary.append(line)
        rs = sorted(r["rate"] for r in rows if r["length"] == L and not r["warmup"])
        med = C.median(rs)
        medians[str(L)] = med
        ls = [r for r in rows if r["length"] == L and not r["warmup"]]
        line = "  %6d tok -> median %7.1f tok/s   (range %.1f-%.1f, n=%d)  sclk %s MHz" % (
            L, med, rs[0], rs[-1], len(rs),
            "/".join(str(x) for x in card_medians(ls, "sclk_mhz")) or "n/a")
        print(line); summary.append(line)
        pr, entry = ref_entry(ref, L)
        if pr is not None:
            e_prompt = (entry or {}).get("prompt", ref.get("prompt"))
            if e_prompt and e_prompt != PROMPT_FAMILY:
                summary.append("        reference %.1f is prompt=%s -- not comparable" % (pr, e_prompt))
            elif ref.get("cap_w") and abs(ref["cap_w"] - cap) > 1:
                summary.append("        reference %.1f is at %s W — not comparable at %d W"
                               % (pr, ref["cap_w"], cap))
            else:
                extra_note = ""
                if "warmup" in ref and ref["warmup"] != a.warmup:
                    extra_note = "  [ref warmup=%s, this run warmup=%d]" % (ref["warmup"], a.warmup)
                summary.append("        reference %.1f — difference %+.1f %%%s"
                               % (pr, (med / pr - 1) * 100, extra_note))
    summary += ["  counted-rep state: sclk %s MHz, power %s W (medians of the prompt windows)"
                % (sclk_med, pw_med)]
    for s in summary:
        print(s)

    man = C.manifest("prefill-long", key, exe=a.exe, exe_sha256=C.sha256(a.exe), model=a.model,
                     kv=a.kv, engine_env=eff_env,
                     protocol={"cell": CELL, "prompt": PROMPT_FAMILY,
                               "prompt_description": "niah haystack, one needle at %g %%, question; "
                                                     "depth_probe --legacy-question seed %d" % (a.depth, a.seed),
                               "lengths": lengths, "reps": a.reps, "warmup": a.warmup,
                               "depth": a.depth, "seed": a.seed,
                               "max_context": max_context, "cold_prompt": True,
                               "env_set": a.env, "env_unset": a.unset},
                     cap_w_at_start=state_start["cap_w"],
                     state_at_start=state_start, state_at_end=state_end,
                     counted={"n": len(counted), "reused_all_zero": reused_all_zero,
                              "sclk_mhz_median": sclk_med, "power_w_median": pw_med},
                     prefill_long=rows, median_tok_s=medians)
    (d / "raw.records.json").write_text(json.dumps(rows, indent=1) + "\n")
    C.write_run(d, man, summary)
    print("\nwrote %s/manifest.json and summary.txt" % d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
