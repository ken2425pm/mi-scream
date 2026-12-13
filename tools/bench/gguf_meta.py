#!/usr/bin/env python3
"""gguf_meta.py — read only the GGUF metadata header (no weights), print the keys that set context.

Written to answer "what is the rotary limit" from the model file itself rather than from memory.
"""
import struct, sys

def rd(f, n): 
    b = f.read(n)
    if len(b) != n: raise EOFError
    return b

def u32(f): return struct.unpack("<I", rd(f, 4))[0]
def u64(f): return struct.unpack("<Q", rd(f, 8))[0]

def rstr(f):
    n = u64(f)
    return rd(f, n).decode("utf-8", "replace")

# value types per GGUF spec
def rval(f, t):
    if t == 0: return struct.unpack("<B", rd(f,1))[0]
    if t == 1: return struct.unpack("<b", rd(f,1))[0]
    if t == 2: return struct.unpack("<H", rd(f,2))[0]
    if t == 3: return struct.unpack("<h", rd(f,2))[0]
    if t == 4: return u32(f)
    if t == 5: return struct.unpack("<i", rd(f,4))[0]
    if t == 6: return struct.unpack("<f", rd(f,4))[0]
    if t == 7: return struct.unpack("<B", rd(f,1))[0]
    if t == 8: return rstr(f)
    if t == 9:
        at, n = u32(f), u64(f)
        return [rval(f, at) for _ in range(n)]
    if t == 10: return u64(f)
    if t == 11: return struct.unpack("<q", rd(f,8))[0]
    if t == 12: return struct.unpack("<d", rd(f,8))[0]
    raise ValueError("type %d" % t)

path = sys.argv[1]
with open(path, "rb") as f:
    if rd(f, 4) != b"GGUF": sys.exit("not a GGUF")
    ver = u32(f); n_tensors = u64(f); n_kv = u64(f)
    print(f"GGUF v{ver}: {n_tensors} tensors, {n_kv} metadata entries\n")
    for _ in range(n_kv):
        k = rstr(f); t = u32(f); v = rval(f, t)
        kl = k.lower()
        if any(s in kl for s in ("context", "rope", "attention", "arch", "n_ctx", "sliding", "yarn", "position")):
            sv = str(v)
            print(f"{k:52s} = {sv[:90]}")
