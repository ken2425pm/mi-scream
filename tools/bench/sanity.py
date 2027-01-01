#!/usr/bin/env python3
"""Short accuracy sanity (default 20+20) with engine/model identity pins.

The change gate before a 500+500 run: a small slice of both sets (20 gsm8k + 20 mmlu, one
engine load, ~2 min) through the repo's accuracy instrument. This replaces the older 50+50
short check. Before anything runs it checks the engine binary and the GGUF against the
expected pins (identity.py): a mismatch prints `MODEL/ENGINE MISMATCH: ...` /
`REFUSING TO RUN` and exits 3, the same failure the llama.cpp 500+500 harness gives.

The 20-item scores are a mixture, not a cell - the 500+500 is the reported number. What
this proves is the tokenizer, the launch and the prompt path: read the printed first miss
(garbage text = decode wrong; `None` = no extractable answer).

  sanity.py --exe <abs bin> --model <gguf> [--items 20] [--vocab V --merges M] [--pins ...]
  default runner: tools/bench/accuracy.sh --exe {exe} --model {model} --sets gsm8k,mmlu \
                     --items N --yes
  a lane runner can replace it:  --runner-cmd '<cmd with {exe} {model} {sets} {items}>'
  (e.g. python3 <lane>/ref/c3_accuracy.py {exe} {model} --sets {sets} --items {items} --out ...)

Normally run through sanity.sh, which owns the editable EXPECT_* pins and the gpu-lease
wrapper.
"""
from __future__ import annotations

import argparse
import pathlib
import shlex
import subprocess
import sys

import identity

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_MODEL = "/media/ken/data/llm/Qwen4-35B-A3B-UD-Q4_K_XL.gguf"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default="", help="engine binary to run")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="GGUF path")
    ap.add_argument("--items", type=int, default=20, help="items per set (20 = sanity)")
    ap.add_argument("--sets", default="gsm8k,mmlu")
    ap.add_argument("--vocab", default="", help="vocab.json for accuracy.sh (model's own BPE)")
    ap.add_argument("--merges", default="", help="merges.txt for accuracy.sh")
    ap.add_argument("--runner-cmd", default="",
                    help="command template with {exe} {model} {sets} {items}")
    ap.add_argument("--expect-exe", default="", help="path the engine binary must resolve to")
    ap.add_argument("--expect-exe-sha256", default="", help="engine binary sha256")
    ap.add_argument("--expect-model", default="", help="path the model file must resolve to")
    ap.add_argument("--expect-arch", default="", help="GGUF general.architecture")
    ap.add_argument("--expect-bytes", type=int, default=0, help="GGUF file size (0=skip)")
    ap.add_argument("--expect-fingerprint", default="",
                    help="sha256 of size || first 64 MiB || last 64 MiB")
    ap.add_argument("--expect-sha256", default="", help="full-file sha256 (slow; empty=skip)")
    ap.add_argument("--precheck", action="store_true",
                    help="identity checks only, print the verdict and exit (0/3)")
    a = ap.parse_args()

    if not a.exe:
        ap.error("--exe is required")
    rc = identity.check(exe=a.exe, model=a.model, expect_exe=a.expect_exe,
                        expect_exe_sha256=a.expect_exe_sha256, expect_model=a.expect_model,
                        expect_arch=a.expect_arch, expect_bytes=a.expect_bytes,
                        expect_fingerprint=a.expect_fingerprint, expect_sha256=a.expect_sha256)
    if rc:
        return rc
    if a.precheck:
        return 0

    if a.runner_cmd:
        cmd = [x.format(exe=a.exe, model=a.model, sets=a.sets, items=str(a.items))
               for x in shlex.split(a.runner_cmd)]
    else:
        cmd = ["bash", str(HERE / "accuracy.sh"), "--exe", a.exe, "--model", a.model,
               "--sets", a.sets, "--items", str(a.items), "--yes"]
        if a.vocab:
            cmd += ["--vocab", a.vocab]
        if a.merges:
            cmd += ["--merges", a.merges]
    print("running: %s" % " ".join(shlex.quote(x) for x in cmd), flush=True)
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
