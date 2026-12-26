#!/usr/bin/env python3
"""perf.py — generation and prefill throughput for one cell, with the protocol recorded.

Generation is the G7 protocol (three recorded prompts, temperature 0.8 seed 1, 128 new tokens,
five interleaved rounds, medians) and prefill is one request per length at 100 / 1,000 / 4,000
tokens of repeated filler text, three reps, medians — the same shapes as
docs/scream-qwen4-gfx900.md. The filler prefill ladder is the LEGACY cell: the standard prefill
prompt is NIAH prose (tools/bench/prefill_long.py) and a filler number must not be compared with
a NIAH one without saying so — see docs/PREFILL-MEASUREMENT.md.

Reported, not adjudicated: numbers print beside the reference values from references.json and
nothing fails for differing.

  perf.py --exe <path> [--model ...] [--kv INT8] [--yes]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C

PROMPTS = ["Write a short paragraph about the ocean.",
           "Explain how a phase-locked loop works.",
           "Describe a spinning rust hard drive."]
ROUNDS, MAXNEW, TEMP, SEED = 5, 128, 0.8, 1
PREFILL_LENGTHS, PREFILL_REPS = [100, 1000, 4000], 3
FILLER = ("The quick brown fox jumps over the lazy dog while a phase-locked loop locks its phase "
          "to a reference clock and a spinning rust drive seeks across platters. ") * 400


def tokenize(text: str, tok_bin: str, model: str) -> list[int]:
    out = subprocess.run([tok_bin, "-m", model, "-p", text, "--ids"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads("[" + out.strip().splitlines()[-1].strip("[]") + "]")


def refs() -> dict:
    p = pathlib.Path(__file__).resolve().parent / "references.json"
    return json.loads(p.read_text()) if p.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--kv", default="INT8", choices=C.KV_LABELS)
    ap.add_argument("--tokenizer", default="/home/ken/llama.cpp/build/bin/llama-tokenize")
    ap.add_argument("--yes", action="store_true", help="skip the proceed question (cap is still printed)")
    a = ap.parse_args()

    cap = C.read_cap()[0] if C.read_cap() else 0
    key = C.cell_key("miscream", a.model, a.kv, cap)
    est = 1.5 + (ROUNDS * len(PROMPTS) + PREFILL_REPS * len(PREFILL_LENGTHS)) * 4 / 60
    if not C.confirm(a.yes, "G7 decode %dx%d + prefill %s" % (ROUNDS * len(PROMPTS), MAXNEW, PREFILL_LENGTHS), est):
        return 0

    if not pathlib.Path(a.exe).exists():
        print("missing binary: %s" % a.exe)
        return 2
    d = C.run_dir("perf", key)
    print("run dir: %s" % d)

    # --- build every request up front: one engine load serves the whole run
    gen, decode_rows, prefill_rows = [], [], []
    for p in PROMPTS:
        ids = tokenize(p, a.tokenizer, a.model)
        for _ in range(ROUNDS):
            decode_rows.append({"prompt": p, "n": len(ids)})
            gen.append("GEN %d seed=%d temperature=%g %s" % (MAXNEW, SEED, TEMP, ",".join(map(str, ids))))
    pool = tokenize(FILLER, a.tokenizer, a.model)
    for n in PREFILL_LENGTHS:
        for r in range(PREFILL_REPS):
            tag = tokenize("run %d of %d\n" % (r, n), a.tokenizer, a.model)
            ids = (tag + pool)[:n]
            prefill_rows.append({"want": n, "rep": r, "prompt_family": "filler"})
            gen.append("GEN 1 seed=0 temperature=0 %s" % ",".join(map(str, ids)))

    print("requests: %d (one load)" % len(gen))
    drv = C.MiScream(a.exe, a.model, a.kv)
    try:
        recs, _ = drv.run(gen)
    except RuntimeError as e:
        print("INSTRUMENT FAILED: %s" % e)
        return 2
    if len(recs) < len(gen):
        print("INSTRUMENT FAILED: %d of %d requests answered" % (len(recs), len(gen)))
        return 2

    out = []
    for row, rec in zip(decode_rows + prefill_rows, recs):
        if "want" not in row:
            row.update(tok_s=C.toks_per_s(rec), generated=rec["generated"],
                       drafts=[rec.get("drafts_accepted", 0), rec.get("drafts_offered", 0)],
                       tokens=rec["tokens"])
        else:
            row.update(prompt_tokens=rec["prompt_tokens"], prompt_ms=rec["prompt_ms"],
                       rate=rec["prompt_tokens"] / (rec["prompt_ms"] / 1000.0) if rec["prompt_ms"] else 0.0,
                       reused=rec.get("reused", 0))
        out.append(row)

    print()
    summary = ["cell: %s" % key, "exe: %s" % a.exe, "sha256: %s" % C.sha256(a.exe),
               "cap_w: %s   (draw at end: %s)" % (C.read_cap(), ["%.0f" % x for x in C.read_draw()]),
               "", "generation (G7: temp %g seed %d, %d new tokens, %d rounds)" % (TEMP, SEED, MAXNEW, ROUNDS)]
    per_prompt = []
    for p in PROMPTS:
        ts = [r["tok_s"] for r in out if r.get("prompt") == p]
        med, lo, hi = C.median(ts), min(ts), max(ts)
        per_prompt.append(med)
        line = '  %-46s median %6.2f  range %5.2f-%5.2f' % ('"%s"' % p[:44], med, lo, hi)
        print(line); summary.append(line)
    allt = [r["tok_s"] for r in out if "want" not in r]
    mean_pp = sum(per_prompt) / len(per_prompt)
    line = "  per-prompt mean %6.2f   pooled ALL median %6.2f  (n=%d)" % (mean_pp, C.median(allt), len(allt))
    print(line); summary.append(line)
    r = refs().get("generation", {})
    if r.get("per_prompt_mean_tok_s"):
        if r.get("cap_w") and abs(r["cap_w"] - cap) > 1:
            summary.append("  reference %.2f tok/s is at %s W; this run is at %d W — not comparable, "
                           "no difference quoted" % (r["per_prompt_mean_tok_s"], r["cap_w"], cap))
        else:
            summary.append("  reference (references.json): %.2f at %s W  — difference %+.1f %%"
                           % (r["per_prompt_mean_tok_s"], r.get("cap_w"),
                              (mean_pp / r["per_prompt_mean_tok_s"] - 1) * 100))

    summary += ["", "prefill: FILLER text (legacy cell; NIAH prose is the standard, use prefill_long.py) "
                    "— one request per length, %d reps, medians" % PREFILL_REPS]
    print()
    for n in PREFILL_LENGTHS:
        rs = sorted(x["rate"] for x in out if x.get("want") == n)
        med = C.median(rs)
        line = "  %5d tok -> median %8.1f tok/s   (%s)" % (n, med, ", ".join("%.0f" % x for x in rs))
        print(line); summary.append(line)
        pr = refs().get("prefill", {}).get(str(n))
        if pr:
            if refs().get("prefill", {}).get("cap_w", cap) and abs(refs()["prefill"]["cap_w"] - cap) > 1:
                summary.append("        reference %.1f is at %s W — not comparable at %d W"
                               % (pr, refs()["prefill"]["cap_w"], cap))
            else:
                summary.append("        reference %.1f — difference %+.1f %%" % (pr, (med / pr - 1) * 100))

    man = C.manifest("perf", key, exe=a.exe, exe_sha256=C.sha256(a.exe), model=a.model,
                     kv=a.kv, protocol={"decode": "G7", "rounds": ROUNDS, "max_new": MAXNEW,
                                        "temp": TEMP, "seed": SEED,
                                        "prefill": PREFILL_LENGTHS, "prefill_reps": PREFILL_REPS,
                                        "prefill_prompt": "filler", "prefill_cell": "cold prompt of length L",
                                        "prefill_note": "filler text is the legacy prefill prompt; "
                                                        "NIAH prose (prefill_long.py) is the standard"},
                     generation_tok_s=allt, per_prompt_mean_tok_s=mean_pp,
                     per_prompt_medians=per_prompt, prefill=out)
    (d / "raw.records.json").write_text(json.dumps(out, indent=1) + "\n")
    C.write_run(d, man, summary)
    print("\nwrote %s/manifest.json and summary.txt" % d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
