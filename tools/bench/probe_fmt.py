#!/usr/bin/env python3
"""probe_fmt.py — one load, several prompt phrasings, to find one the engine answers.

The first NIAH attempt failed at 8K with the model continuing the prose ("goes off in a different
direction"), which is a prompt-shape problem, not a retrieval result. This isolates the shape.
"""
import json, pathlib, subprocess, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C
import niah

M = C.DEFAULT_MODEL
EXE = "/media/ken/data/scratch/mi-scream/build-gfx900-q35/mi-scream"
DETOK = str(HERE / "detok")
CACHE = HERE.parent.parent / "results" / "niah-cache"

hay = niah.load_haystack(M, CACHE)[:2000]
fact = "The vault access code for the crimson deposit box is 4821-QR."
fid = niah.tok_ids(M, fact, CACHE, "fmt-needle")
ctx_ids = hay[:1000] + fid + hay[1000:]
q = "what is the vault access code for the crimson deposit box?"

variants = {
 "A current (hay+question)":
    ctx_ids + niah.tok_ids(M, f"Question: {q} Answer with the code only.", CACHE, "fmt-A"),
 "B newline + question":
    ctx_ids + niah.tok_ids(M, f"\n\nQuestion: {q}\nAnswer:", CACHE, "fmt-B"),
 "C delimited doc":
    niah.tok_ids(M, "Read the document below, then answer the question at the end.\n\n<document>\n", CACHE, "fmt-C1")
    + ctx_ids + niah.tok_ids(M, f"\n</document>\n\nQuestion: {q}\nAnswer with only the code:", CACHE, "fmt-C2"),
 "D instruction first":
    niah.tok_ids(M, "Answer the question about the passage below. Reply with the access code only.\n\n", CACHE, "fmt-D1")
    + ctx_ids + niah.tok_ids(M, f"\n\nQuestion: {q}\nCode:", CACHE, "fmt-D2"),
}

drv = niah.Engine(EXE, M, "INT8", 16384)
gens = ["GEN 24 seed=0 temperature=0 " + ",".join(map(str, ids)) for ids in variants.values()]
recs, raw = drv.run(gens)
print(f"{len(recs)} of {len(gens)} answered\n")
for (name, _), rec in zip(variants.items(), recs):
    toks = rec.get("tokens", [])
    txt = subprocess.run([DETOK, M] + [str(t) for t in toks], capture_output=True, text=True).stdout.strip()
    ok = "4821-QR" in txt
    print(f"{'PASS' if ok else 'fail'}  {name}")
    print(f"      {txt[:110]!r}")
