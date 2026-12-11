#!/usr/bin/env python3
"""smoke.py — is this engine healthy right now? Load it, answer once, report.

Three things a smoke run is for: the engine reaches READY, a greedy answer comes back, and (if a
`hc_bench` binary is given) the kernel still produces the recorded `mixed` checksum at T=1..3.
Safe at any power cap: it is one short request, not a sustained load.

  smoke.py --exe <path> [--hc-bench <hc_bench path>] [--kv INT8] [--yes]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C

PROMPT = "The capital of France is"
MAXNEW = 8
MIXED_T2 = "355e99a753f42a6a"     # the recorded k_hc reference checksum at T=2


def tokenize(text: str, tok_bin: str, model: str) -> list[int]:
    out = subprocess.run([tok_bin, "-m", model, "-p", text, "--ids"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads("[" + out.strip().splitlines()[-1].strip("[]") + "]")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--kv", default="INT8", choices=C.KV_LABELS)
    ap.add_argument("--hc-bench", default="")
    ap.add_argument("--tokenizer", default="/home/ken/llama.cpp/build/bin/llama-tokenize")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    cap = C.read_cap()[0] if C.read_cap() else 0
    key = C.cell_key("miscream", a.model, a.kv, cap)
    if not C.confirm(a.yes, "one short greedy answer" + (" + hc_bench T=1..3" if a.hc_bench else ""), 2.5):
        return 0
    if not pathlib.Path(a.exe).exists():
        print("missing binary: %s" % a.exe)
        return 2

    d = C.run_dir("smoke", key)
    print("run dir: %s" % d)
    ids = tokenize(PROMPT, a.tokenizer, a.model)
    gen = ["GEN %d seed=0 temperature=0 %s" % (MAXNEW, ",".join(map(str, ids)))]
    drv = C.MiScream(a.exe, a.model, a.kv, timeout=1800)
    try:
        recs, raw = drv.run(gen)
    except RuntimeError as e:
        print("INSTRUMENT FAILED: %s" % e)
        return 2
    (d / "engine.out").write_text(raw)
    r = recs[0]
    summary = ["cell: %s" % key, "exe: %s" % a.exe, "sha256: %s" % C.sha256(a.exe),
               "", "engine reached READY and answered:",
               "  prompt_tokens %d   generated %d   finish=%s" % (r["prompt_tokens"], r["generated"], r["finish"]),
               "  prefill %.0f ms   decode %.0f ms   %.1f tok/s"
               % (r["prompt_ms"], r["decode_ms"], C.toks_per_s(r)),
               "  tokens %s" % r["tokens"]]
    for line in summary[3:]:
        print(line)

    hc = None
    if a.hc_bench:
        hc = {}
        for t in (1, 2, 3):
            p = subprocess.run([a.hc_bench, str(t), "200"], capture_output=True, text=True, timeout=600)
            mixed = ""
            for line in p.stdout.splitlines():
                if "checksums:" in line:
                    for tok in line.split():
                        if tok.startswith("mixed"):
                            mixed = line.split()[2]
            hc[t] = mixed
            print("  hc_bench T=%d  mixed %s%s" % (t, mixed, "" if t != 2 else
                                                  ("  (reference %s: %s)" % (MIXED_T2, "same" if mixed == MIXED_T2 else "different"))))
        summary += ["", "hc_bench (400 calls at T=2 not run; 200 here):"] + \
                   ["  T=%d mixed %s" % (t, v) for t, v in hc.items()]

    man = C.manifest("smoke", key, exe=a.exe, exe_sha256=C.sha256(a.exe), model=a.model, kv=a.kv,
                     answered=True, tokens=r["tokens"], tok_s=C.toks_per_s(r), hc_bench=hc,
                     hc_bench_reference_t2=MIXED_T2)
    C.write_run(d, man, summary)
    print("\nwrote %s/manifest.json and summary.txt" % d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
