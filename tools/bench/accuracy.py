#!/usr/bin/env python3
"""accuracy.py — the 500-item sets for one cell: score against the dataset key, plus the stream md5.

The score is what compares engines (llama.cpp's tokens differ legitimately from ours); the md5 is
an identity check within a cell — a re-run of the same build, model, KV and cap must reproduce it.
Both are recorded and both are printed beside their references. Nothing is adjudicated.

  accuracy.py --exe <path> [--sets gsm8k,mmlu] [--items N] [--kv INT8] [--yes]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C

REPO = C.REPO
TESTS = REPO / "tests"
sys.path.insert(0, str(TESTS))

# regression.py reads these at import time, so they must be in the environment *before* it is
# imported — and its own defaults are repo-relative paths this box does not have populated
# (models/ is gitignored), which is how a first run produced GEN lines with no ids at all.
DEFAULT_TOKENIZER = "/home/ken/llama.cpp/build/bin/llama-tokenize"
DEFAULT_VOCAB = "/media/ken/data/scratch/scream-qwen4-model/tokenizer/vocab.json"
DEFAULT_MERGES = "/media/ken/data/scratch/scream-qwen4-model/tokenizer/merges.txt"

GATES = {"gsm8k": "e4109927cbd7f5d91789e456646c1f7d",
         "mmlu": "69bd37442fb457277777d0c4d8ae7143"}

R = None      # tests/regression.py, imported in main() after the environment is set


def write_gen(name: str, path: pathlib.Path, limit: int, workers: int = 8) -> list[str]:
    """GEN lines for one set, tokenised in a pool and written as they arrive.

    Byte-identical in format to tests/regression.py's gen_scream: "GEN <max_new> seed=0
    temperature=0 <ids>", same tokeniser binary, same dataset order.
    """
    global R
    rows, n = R.load_set(name)
    if limit:
        rows = rows[:limit]
    texts = [R.prompt(name, r) for r in rows]
    ids = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for k, got in enumerate(pool.map(R.tok_ids, texts), 1):
            ids.append(got)
            if k % 50 == 0:
                print("  tokenised %d/%d %s prompts" % (k, len(texts), name), flush=True)
    lines = ["GEN %d seed=0 temperature=0 %s" % (n, ",".join(map(str, i))) for i in ids]
    path.write_text("\n".join(lines) + "\n")
    print("wrote %s: %d GEN lines (max_new %d)" % (path, len(lines), n), flush=True)
    return lines


def stream_md5(t_lines: list[str]) -> str:
    """md5 over the T lines exactly as `grep '^T ' | md5sum` computes it."""
    return hashlib.md5("".join(l + "\n" for l in t_lines).encode()).hexdigest()


def refs() -> dict:
    p = HERE / "references.json"
    return json.loads(p.read_text()) if p.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--kv", default="INT8", choices=C.KV_LABELS)
    ap.add_argument("--sets", default="gsm8k,mmlu")
    ap.add_argument("--items", type=int, default=0, help="limit items per set (0 = all 500)")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--vocab", default=DEFAULT_VOCAB)
    ap.add_argument("--merges", default=DEFAULT_MERGES)
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    sets = [s.strip() for s in a.sets.split(",") if s.strip()]

    missing = [p for p in (a.model, a.tokenizer, a.vocab, a.merges) if not pathlib.Path(p).exists()]
    if missing:
        print("INSTRUMENT FAILED: missing %s" % ", ".join(missing))
        return 2
    os.environ.update(BASE=str(REPO), TESTS=str(TESTS), MODEL=a.model,
                      LLAMA_TOKENIZE=a.tokenizer, VOCAB=a.vocab, MERGES=a.merges)
    global R
    try:
        import regression               # prompts, GEN lines, extraction, dataset key
        import tokenizers               # noqa: F401  (regression.decode_ids needs it)
        R = regression
    except ImportError as e:
        print("INSTRUMENT FAILED: %s — run with an interpreter that has `tokenizers` "
              "(BENCH_PYTHON=/home/ken/strata/.venv/bin/python)" % e)
        return 2

    cap = C.read_cap()[0] if C.read_cap() else 0
    key = C.cell_key("miscream", a.model, a.kv, cap)
    n_items = a.items or 500
    est = 1.5 + sum((n_items * (256 if s == "gsm8k" else 8)) / 60.0 / 45.0 for s in sets)
    if not C.confirm(a.yes, "%s%s at %s" % (a.sets, "" if not a.items else " (%d items each)" % a.items,
                                            a.kv), est):
        return 0
    if not pathlib.Path(a.exe).exists():
        print("missing binary: %s" % a.exe)
        return 2

    d = C.run_dir("accuracy", key)
    print("run dir: %s" % d)

    # one engine load for every set: build the GEN lines per set, keep the boundaries.
    # tests/regression.py can write these too, but it tokenises serially and (measured) stalls
    # without flushing, so the lines are built here: same format, same tokeniser, in a pool,
    # flushed per item, with the count printed so the log shows progress.
    plan, gen = [], []
    for s in sets:
        genfile = d / ("%s.gen" % s)
        lines = write_gen(s, genfile, a.items)
        plan.append({"set": s, "n": len(lines), "start": len(gen)})
        gen += lines
    print("requests: %d (one load)" % len(gen), flush=True)

    drv = C.MiScream(a.exe, a.model, a.kv)
    try:
        recs, raw = drv.run(gen)
    except RuntimeError as e:
        print("INSTRUMENT FAILED: %s" % e)
        return 2
    (d / "engine.out").write_text(raw)
    if len(recs) < len(gen):
        print("INSTRUMENT FAILED: %d of %d requests answered" % (len(recs), len(gen)))
        return 2

    summary = ["cell: %s" % key, "exe: %s" % a.exe, "sha256: %s" % C.sha256(a.exe),
               "items per set: %d" % n_items, ""]
    results = {}
    for p in plan:
        s, n = p["set"], p["n"]
        toks = [r["tokens"] for r in recs[p["start"]:p["start"] + n]]
        # score against the dataset key: decode each answer and extract the comparable token
        hits, misses = 0, []
        for i, ids in enumerate(toks):
            text = R.decode_ids(ids)
            got, want = R.extract(s, text), R.dataset_key(s, i)
            if got == want:
                hits += 1
            else:
                misses.append({"i": i, "want": want, "got": got})
        md5 = stream_md5(["T %d" % t for ids in toks for t in ids])
        results[s] = {"score": hits, "n": n, "md5": md5, "misses": misses[:20]}
        head = "%s: %d/%d (%.1f %%)  stream md5 %s" % (s, hits, n, 100.0 * hits / n, md5)
        print(head)
        summary.append(head)
        g = GATES.get(s)
        if g:
            summary.append("   recorded md5 %s — %s" % (g, "same" if md5 == g else "different"))
        rr = refs().get("accuracy", {}).get(s)
        if rr:
            if rr.get("cap_w") and abs(rr["cap_w"] - cap) > 1:
                summary.append("   recorded score %d/%d is at %s W; this run is at %d W — not comparable"
                               % (rr["score"], rr["n"], rr["cap_w"], cap))
            elif rr.get("n") != n:
                summary.append("   recorded score %d/%d (%s) — this run is a %d-item subset, not comparable"
                               % (rr["score"], rr["n"], rr.get("note", ""), n))
            else:
                summary.append("   recorded score %d/%d (%s) — difference %+d"
                               % (rr["score"], rr["n"], rr.get("note", ""), hits - rr["score"]))

    man = C.manifest("accuracy", key, exe=a.exe, exe_sha256=C.sha256(a.exe), model=a.model,
                     kv=a.kv, items=n_items, sets=results)
    (d / "tokens.json").write_text(json.dumps(
        {p["set"]: [r["tokens"] for r in recs[p["start"]:p["start"] + p["n"]]] for p in plan}, indent=1) + "\n")
    C.write_run(d, man, summary)
    print("\nwrote %s/manifest.json, summary.txt, engine.out, tokens.json" % d)
    for s in results:
        if results[s]["misses"]:
            print("first %s miss: %s" % (s, results[s]["misses"][0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
