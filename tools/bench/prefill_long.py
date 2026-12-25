#!/usr/bin/env python3
"""prefill_long.py — long-prompt prefill throughput for one cell, with the protocol recorded.

The long sibling of perf.py's 100 / 1k / 4k prefill cell: the same NIAH prompt the depth probe
uses (niah.py haystack, one needle at 50 %, question at the end; the depth probe's
--legacy-question seed, 32,830 tokens at --length 32768), one request per rep, three reps,
medians. Reported, not adjudicated: numbers print beside references.json and nothing fails for
differing.

  prefill_long.py --exe <path> [--length 32768] [--reps 3] [--kv INT8] [--yes]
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
DEFAULT_LENGTH, REPS, DEPTH, SEED = 32768, 3, 50.0, 1


def refs() -> dict:
    p = HERE / "references.json"
    return json.loads(p.read_text()) if p.exists() else {}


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
        e.update(self.extra_env)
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--kv", default="INT8", choices=C.KV_LABELS)
    ap.add_argument("--length", type=int, default=DEFAULT_LENGTH)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--depth", type=float, default=DEPTH, help="needle position, percent of the haystack")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--cache", default=str(REPO / "results" / "niah-cache"))
    ap.add_argument("--max-context", type=int, default=None, help="default: length + 2304")
    ap.add_argument("--env", action="append", default=[], help="extra engine env KEY=VALUE (after ENGINE_ENV)")
    ap.add_argument("--unset", action="append", default=[], help="drop an ENGINE_ENV key for this run")
    ap.add_argument("--yes", action="store_true", help="skip the proceed question (cap is still printed)")
    a = ap.parse_args()

    cap = C.read_cap()[0] if C.read_cap() else 0
    key = C.cell_key("miscream", a.model, a.kv, cap)
    est = 4 + a.reps * 4 / 60
    if not C.confirm(a.yes, "prefill %d tok x %d reps" % (a.length, a.reps), est):
        return 0
    if not pathlib.Path(a.exe).exists():
        print("missing binary: %s" % a.exe)
        return 2

    prompt, expected, placed = prompt_ids(a.length, a.model, pathlib.Path(a.cache), a.seed, a.depth)
    print("prompt %d tok, expected %s, planted %s" % (len(prompt), expected, placed))

    # one tag per rep (as perf.py does) so no rep reuses the previous prompt from the conversation cache
    reqs, rows = [], []
    for r in range(a.reps):
        tag = C.tokenize("run %d of %d\n" % (r, a.reps), a.tokenizer, a.model)
        reqs.append("GEN 1 seed=0 temperature=0 " + ",".join(map(str, tag + prompt)))
        rows.append({"rep": r, "tag_tokens": len(tag)})

    extra = {}
    for kv in a.env:
        k, _, v = kv.partition("=")
        extra[k] = v
    for k in a.unset:
        extra[k] = None   # marker: drop after the base env is built

    class Eng2(Eng):
        def env(self):
            e = super().env()
            for k, v in extra.items():
                if v is None:
                    e.pop(k, None)
                else:
                    e[k] = v
            return e

    d = C.run_dir("prefill-long", key)
    print("run dir: %s" % d)
    drv = Eng2(a.exe, a.model, a.kv, a.max_context or (a.length + 2304))
    try:
        recs, _ = drv.run(reqs)
    except RuntimeError as e:
        print("INSTRUMENT FAILED: %s" % e)
        return 2
    if len(recs) < len(reqs):
        print("INSTRUMENT FAILED: %d of %d requests answered" % (len(recs), len(reqs)))
        return 2

    for row, rec in zip(rows, recs):
        row.update(prompt_tokens=rec["prompt_tokens"], prompt_ms=rec["prompt_ms"],
                   rate=rec["prompt_tokens"] / (rec["prompt_ms"] / 1000.0) if rec["prompt_ms"] else 0.0,
                   reused=rec.get("reused", 0))
    rs = sorted(x["rate"] for x in rows)
    med = C.median(rs)
    summary = ["cell: %s" % key, "exe: %s" % a.exe, "sha256: %s" % C.sha256(a.exe),
               "cap_w: %s   (draw at end: %s)" % (C.read_cap(), ["%.0f" % x for x in C.read_draw()]),
               "", "prefill_long: %d-token NIAH prompt (needle %g %%), legacy-question seed %d, "
               "%d reps, medians" % (a.length, a.depth, a.seed, a.reps)]
    for row in rows:
        summary.append("  rep %d  %6d tok  %8.1f ms  %7.1f tok/s  reused %s"
                       % (row["rep"], row["prompt_tokens"], row["prompt_ms"], row["rate"], row["reused"]))
    line = "  %6d tok -> median %7.1f tok/s   (range %.1f-%s)" % (a.length, med, rs[0], "%.1f" % rs[-1])
    print(line); summary.append(line)
    ref = refs().get("prefill_long", {})
    pr = ref.get(str(a.length))
    if pr:
        if ref.get("cap_w") and abs(ref["cap_w"] - cap) > 1:
            summary.append("        reference %.1f is at %s W — not comparable at %d W" % (pr, ref["cap_w"], cap))
        else:
            summary.append("        reference %.1f — difference %+.1f %%" % (pr, (med / pr - 1) * 100))
    for s in summary:
        print(s)
    man = C.manifest("prefill-long", key, exe=a.exe, exe_sha256=C.sha256(a.exe), model=a.model, kv=a.kv,
                     protocol={"length": a.length, "reps": a.reps, "depth": a.depth, "seed": a.seed,
                               "prompt": "niah haystack, one needle, question; depth_probe --legacy-question",
                               "max_context": a.max_context or (a.length + 2304), "env_set": a.env, "env_unset": a.unset},
                     prefill_long=rows, median_tok_s=med)
    (d / "raw.records.json").write_text(json.dumps(rows, indent=1) + "\n")
    C.write_run(d, man, summary)
    print("\nwrote %s/manifest.json and summary.txt" % d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
