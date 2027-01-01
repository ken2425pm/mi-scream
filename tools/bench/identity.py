#!/usr/bin/env python3
"""Engine and model identity pins shared by the bench harnesses.

A run on the wrong engine binary or the wrong GGUF produces a plausible number for the
wrong thing. `llamacpp_crossref.py` and `sanity.py` call `check()` before sending a
prompt: the engine binary (path, sha256) and the GGUF (path, general.architecture, size,
head+tail fingerprint) must match the expected pins, or the run prints

    MODEL/ENGINE MISMATCH: <what differs>
    REFUSING TO RUN: the engine or model being used does not match the expected one

and exits 3 before any prompt or GPU lease. Pass the pins as flags (or through the
EXPECT_* block of the .sh wrapper); an empty pin is not checked.
"""
from __future__ import annotations

import hashlib
import pathlib
import struct

FP_CHUNK = 64 * 1024 * 1024   # first + last 64 MiB covers header and tail of a GGUF


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gguf_identity(path: str) -> dict:
    """GGUF header facts (architecture, name) and a fast head+tail fingerprint."""
    p = pathlib.Path(path)
    sz = p.stat().st_size
    h = hashlib.sha256()
    h.update(sz.to_bytes(8, "little"))
    with open(p, "rb") as f:
        h.update(f.read(FP_CHUNK))
        f.seek(max(0, sz - FP_CHUNK))
        h.update(f.read(FP_CHUNK))
    arch = name = None
    szmap = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(p, "rb") as f:
        if f.read(4) != b"GGUF":
            raise RuntimeError("not a GGUF file: %s" % path)
        f.read(4)                       # version
        f.read(8)                       # tensor count
        n_kv = struct.unpack("<Q", f.read(8))[0]

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def skip(t):
            if t == 8:
                return rstr()
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                if et == 8:
                    return [rstr() for _ in range(n)]
                f.seek(szmap[et] * n, 1)
                return None
            return f.read(szmap[t])

        for _ in range(n_kv):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            v = skip(t)
            if k == "general.architecture":
                arch = v
            elif k == "general.name":
                name = v
            if arch is not None and (name is not None or not k.startswith("general.")):
                break
    return {"path": str(p.resolve()), "bytes": sz, "architecture": arch, "name": name,
            "fingerprint": h.hexdigest()}


def check(exe: str = "", model: str = "", expect_exe: str = "", expect_exe_sha256: str = "",
          expect_model: str = "", expect_arch: str = "", expect_bytes: int = 0,
          expect_fingerprint: str = "", expect_sha256: str = "") -> int:
    """Print the identity lines; return 0 when exe/model match the pins, 3 otherwise."""
    bad = []
    if exe:
        if not pathlib.Path(exe).exists():
            print("INSTRUMENT FAILED: missing engine %s" % exe)
            return 2
        exe_path = str(pathlib.Path(exe).resolve())
        exe_sha = sha256_file(exe)
        print("identity: exe %s  sha256=%s" % (exe_path, exe_sha), flush=True)
        if expect_exe and exe_path != str(pathlib.Path(expect_exe).resolve()):
            bad.append("engine path %s != expected %s" % (exe, expect_exe))
        if expect_exe_sha256 and exe_sha != expect_exe_sha256:
            bad.append("engine sha256 %s != expected %s" % (exe_sha, expect_exe_sha256))
    if model:
        if not pathlib.Path(model).exists():
            print("INSTRUMENT FAILED: missing model %s" % model)
            return 2
        try:
            ident = gguf_identity(model)
        except Exception as e:  # noqa: BLE001
            print("CHECK FAILED: cannot read model identity: %s" % e)
            return 3
        print("identity: model %s  arch=%s  name=%s  bytes=%d  fp=%s" % (
            ident["path"], ident["architecture"], ident["name"], ident["bytes"],
            ident["fingerprint"]), flush=True)
        if expect_model and ident["path"] != str(pathlib.Path(expect_model).resolve()):
            bad.append("model path %s != expected %s" % (model, expect_model))
        if expect_arch and ident["architecture"] != expect_arch:
            bad.append("model architecture %r != expected %r"
                       % (ident["architecture"], expect_arch))
        if expect_bytes and ident["bytes"] != expect_bytes:
            bad.append("model size %d != expected %d" % (ident["bytes"], expect_bytes))
        if expect_fingerprint and ident["fingerprint"] != expect_fingerprint:
            bad.append("model fingerprint %s != expected %s"
                       % (ident["fingerprint"], expect_fingerprint))
        if expect_sha256:
            got = sha256_file(model)
            if got != expect_sha256:
                bad.append("model sha256 %s != expected %s" % (got, expect_sha256))
    if bad:
        for msg in bad:
            print("MODEL/ENGINE MISMATCH: %s" % msg)
        print("REFUSING TO RUN: the engine or model being used does not match the expected one "
              "(edit the EXPECT_* pins, or unset them)")
        return 3
    print("identity check OK", flush=True)
    return 0
