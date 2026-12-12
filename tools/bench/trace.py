#!/usr/bin/env python3
"""trace.py — where the decode step's time goes, by kernel, for one cell.

Runs the engine under `rocprofv3 --kernel-trace`, reads the ROCpd database directly (SQLite;
`rocpd2csv` is broken on TheRock 10.3 — see the runbook), and prints per-kernel time and the
family rollup the README quotes.

Two hard requirements, both learned the hard way and both checked here:

1. **The binary must be a profiling build.** The engine ends with `std::_Exit(0)`, which runs no
   `atexit` handlers, so rocprofv3 never finalizes and writes no database at all — the trace is
   silently empty while the run looks successful. Build with `FNX_EXIT_CLEAN` support (grep the
   binary for the string) and this script sets the gate.
2. **Do not run it inside a small memory cgroup.** The engine needs ~15 GB of file/shmem pages
   and dies mid-load at 4 GB. Under Hermes that means a `systemd-run --user` unit, not a
   background worker.

A traced run is not a timing measurement: shares are what it is for.

  trace.py --exe <profiling build> [--requests 16] [--model ...] [--yes]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C

PROMPTS = ["Write a short paragraph about the ocean.",
           "Explain how a phase-locked loop works.",
           "Describe a spinning rust hard drive."]
TOKENIZER = "/home/ken/llama.cpp/build/bin/llama-tokenize"

# Names as they appear after demangling (no fnx:: prefix, no template arguments). The expert-row
# kernel was k_moe_rows_w when the README's table was taken on 2026-12-06 and is k_moe_rows<...>
# in the current build, so both spellings map to the same bucket.
FAMILIES = [
    ("k_hc", "hyper-connections"),
    ("k_q8s", "Q8_0 dense matvecs"),
    ("k_moe_rows", "expert rows"),
    ("k_ring", "cross-card sum through pinned host"),
    ("k_router_route", "top-8 selection"),
    ("k_topk_rows", "top-k rows"),
    ("k_gdn", "GDN core"),
    ("k_attn", "attention"),
    ("k_idx", "index select/score"),
]



def table(agg, calls, top, unit="us"):
    """Rows of (name, us, share, calls, us/call), longest first."""
    total = sum(agg.values())
    rows = []
    for n, ns in sorted(agg.items(), key=lambda kv: -kv[1])[:top]:
        us = ns / 1e3
        rows.append((n, us, 100 * ns / total, calls[n], us / calls[n] if calls[n] else 0.0))
    return rows, total / 1e3


def render(rows, total_us, title, meta):
    out = ["%-44s %10s %7s %8s %9s" % (title[:44], "us", "share", "calls", "us/call")]
    for n, us, share, calls, per in rows:
        out.append("%-44s %10.1f %6.1f%% %8d %9.2f" % (n[:44], us, share, calls, per))
    out.append("%-44s %10.1f %6.1f%%" % ("TOTAL", total_us, 100.0))
    return out


def html_report(rows, famrows, total_us, meta, path):
    def tbody(rs):
        return "\n".join(
            "<tr><td class=n>%s</td><td>%.1f</td><td>%.1f%%</td><td>%d</td><td>%.2f</td></tr>"
            % (n, us, sh, c, per) for n, us, sh, c, per in rs)
    doc = """<!doctype html><meta charset=utf-8><title>%(title)s</title>
<style>
 body{font:14px/1.5 system-ui,sans-serif;margin:24px;color:#111;background:#fff;max-width:1000px}
 h1{font-size:19px;margin:0 0 2px} .sub{color:#555;font-size:12px;margin-bottom:18px}
 table{border-collapse:collapse;width:100%%;margin:10px 0 26px;font-variant-numeric:tabular-nums}
 th,td{padding:4px 8px;border-bottom:1px solid #e5e5e5;text-align:right;font-size:13px}
 th{text-align:right;font-weight:600;border-bottom:2px solid #bbb}
 td.n,th.n{text-align:left;font-family:ui-monospace,monospace;font-size:12.5px}
 tr:last-child td{font-weight:600;border-top:2px solid #bbb}
 code{background:#f4f4f4;padding:1px 4px;border-radius:3px;font-size:12px}
 @media(prefers-color-scheme:dark){body{background:#141414;color:#e8e8e8}
  td,th{border-color:#333} th{border-bottom-color:#555} code{background:#222}}
</style>
<h1>%(title)s</h1><div class=sub>%(meta)s</div>
<h2 style="font-size:15px">By kernel</h2>
<table><tr><th class=n>kernel</th><th>µs</th><th>share</th><th>calls</th><th>µs/call</th></tr>
%(kern)s</table>
<h2 style="font-size:15px">By family</h2>
<table><tr><th class=n>family</th><th>µs</th><th>share</th><th>calls</th><th>µs/call</th></tr>
%(fam)s</table>
<p class=sub>%(note)s</p>
""" % dict(title=meta["title"], meta=meta["sub"], kern=tbody(rows), fam=tbody(famrows),
           note=meta["note"])
    path.write_text(doc)


def family(name: str) -> str:
    for prefix, label in FAMILIES:
        if name.startswith(prefix):
            return label
    return "other"


def profiling_build(exe: str) -> bool:
    """The gate string is compiled in, so its presence is the test."""
    with open(exe, "rb") as f:
        return b"FNX_EXIT_CLEAN" in f.read()


def aggregate(db: pathlib.Path, top: int = 18, window_ms: float = 0.0):
    """window_ms > 0 restricts the sum to the last window_ms of dispatch time, so a decode window
    can be compared with an earlier table taken the same way (load and warm-up excluded)."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tabs = [r[0] for r in con.execute(
        "select name from sqlite_master where type='table' order by name")]
    ktab = next((t for t in tabs if "kernel_dispatch" in t and not t.endswith("property")), None)
    if not ktab:
        raise RuntimeError("no kernel dispatch table in %s (tables: %s)" % (db, ", ".join(tabs)))
    cols = [c[1] for c in con.execute("pragma table_info(%s)" % ktab)]
    if "kernel_id" not in cols:
        raise RuntimeError("no kernel_id column: " + ", ".join(cols))

    # kernel_id indexes the symbol table, not the string table — the ROCpd table names carry a
    # session suffix, so match by prefix.
    symtab = next((t for t in tabs if t.startswith("rocpd_info_kernel_symbol")), None)
    names = {}
    if symtab:
        ncols = [c[1] for c in con.execute("pragma table_info(%s)" % symtab)]
        namecol = "display_name" if "display_name" in ncols else "kernel_name"
        for i, s in con.execute("select id, %s from %s" % (namecol, symtab)):
            names[i] = s
    if not names and "rocpd_string" in tabs:
        scols = [c[1] for c in con.execute("pragma table_info(rocpd_string)")]
        idc = "id" if "id" in scols else scols[0]
        strc = "string" if "string" in scols else scols[-1]
        for i, s in con.execute("select %s, %s from rocpd_string" % (idc, strc)):
            names[i] = s

    def short(s: str) -> str:
        # display_name is demangled and cut mid-signature; the anonymous namespace contains a
        # '(' that a naive split would mistake for the parameter list.
        s = s.replace("(anonymous namespace)::", "").replace("void ", "").strip()
        s = s.split("(")[0].strip()
        return s[5:] if s.startswith("fnx::") else s

    tmax = con.execute("select max(end) from %s" % ktab).fetchone()[0] or 0
    floor = tmax - window_ms * 1e6 if window_ms else 0

    agg, calls = {}, {}
    for kid, st, en in con.execute("select kernel_id, start, end from %s where start >= ?"
                                   % ktab, (floor,)):
        n = short(names.get(kid, str(kid)))
        if n.startswith("__amd_rocclr") or n.startswith("fillBuffer") or "memcpy" in n.lower():
            continue
        agg[n] = agg.get(n, 0) + (en - st)
        calls[n] = calls.get(n, 0) + 1
    if not agg:
        raise RuntimeError("kernel dispatch table is empty")
    return agg, calls



def present(d, agg, calls, top, window_ms, src, meta_extra=""):
    fam = {}
    for n, ns in agg.items():
        f = family(n)
        t, c = fam.get(f, (0, 0))
        fam[f] = (t + ns, c + calls[n])
    rows, total_us = table(agg, calls, top)
    famrows, famtotal = table({f: t for f, (t, c) in fam.items()},
                              {f: c for f, (t, c) in fam.items()}, len(fam))
    print("\n".join(render(rows, total_us, "kernel", None)))
    print("\nby family:")
    print("\n".join(render(famrows, famtotal, "family", None)))
    win = ("last %.0f ms of dispatch time" % window_ms) if window_ms else "whole run"
    meta = {
        "title": "mi-scream kernel profile",
        "sub": "source: %s &nbsp;·&nbsp; window: %s &nbsp;·&nbsp; %d dispatches &nbsp;·&nbsp; "
               "dispatch time summed across both cards" % (src, win, sum(calls.values())),
        "note": meta_extra or ("A profiled run is not a timing measurement: read the times and "
                               "shares, not a token rate."),
    }
    out = d / "report.html"
    html_report(rows, famrows, total_us, meta, out)
    print("\nreport: %s" % out)
    return rows, famrows, total_us

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", default="", help="a profiling build (FNX_EXIT_CLEAN present); required unless --from-db")
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--kv", default="INT8", choices=C.KV_LABELS)
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--top", type=int, default=18)
    ap.add_argument("--window-ms", type=float, default=0.0,
                    help="restrict to the last N ms of dispatch time (0 = whole run)")
    ap.add_argument("--rocprof", default="rocprofv3")
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--from-db", default="", help="re-aggregate an existing ROCpd database instead of tracing")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    if a.from_db:
        db = pathlib.Path(a.from_db)
        agg, calls = aggregate(db, a.top, a.window_ms)
        d = db.parent                      # walk up to the run directory that owns the manifest
        for _ in range(4):
            if (d / "manifest.json").exists():
                break
            d = d.parent
        present(d, agg, calls, a.top, a.window_ms, str(db))
        return 0

    if not a.exe:
        print("--exe is required (or use --from-db to re-aggregate a finished trace)")
        return 2
    if not pathlib.Path(a.exe).exists():
        print("missing binary: %s" % a.exe)
        return 2
    if not profiling_build(a.exe):
        print("INSTRUMENT FAILED: %s has no FNX_EXIT_CLEAN gate, so it exits through std::_Exit "
              "and rocprofv3 writes no trace. Build a profiling binary (prof-%s patch) and point "
              "--exe at it." % (a.exe, "clean-exit"))
        return 2
    if not shutil.which(a.rocprof):
        print("INSTRUMENT FAILED: %s not on PATH (ROCm bin dir)" % a.rocprof)
        return 2

    cap = C.read_cap()[0] if C.read_cap() else 0
    key = C.cell_key("miscream", a.model, a.kv, cap)
    if not C.confirm(a.yes, "kernel trace, %d requests" % a.requests, 5):
        return 0

    d = C.run_dir("trace", key)
    out = d / "trace"
    out.mkdir(exist_ok=True)
    gen = []
    for i in range(a.requests):
        ids = C.tokenize(PROMPTS[i % len(PROMPTS)], a.tokenizer, a.model)
        gen.append("GEN %d seed=1 temperature=0.8 %s"
                   % (a.max_new, ",".join(map(str, ids))))
    (d / "requests.gen").write_text("\n".join(gen) + "\n")

    drv = C.MiScream(a.exe, a.model, a.kv, timeout=3600)
    env = drv.env()
    env["FNX_EXIT_CLEAN"] = "1"          # the gate that lets the profiler finalize
    argv = [a.rocprof, "-d", str(out), "-f", "rocpd", "--kernel-trace", "--"] + drv.argv()
    print("tracing %d requests into %s" % (len(gen), out), flush=True)
    p = subprocess.run(argv, input="\n".join(gen) + "\n", capture_output=True, text=True,
                       env=env, cwd=str(C.REPO / "engine"), timeout=5400)
    (d / "engine.out").write_text(p.stdout)
    (d / "engine.err").write_text(p.stderr)
    dones = [l for l in p.stdout.splitlines() if l.startswith("DONE")]
    print("requests answered: %d" % len(dones), flush=True)

    dbs = sorted(out.glob("**/*.db"))
    if not dbs:
        print("INSTRUMENT FAILED: no ROCpd database written — the profiler did not finalize "
              "(engine.out has %d DONE lines). See tools/bench/README in the runbook." % len(dones))
        return 2
    try:
        agg, calls = aggregate(dbs[0], a.top, a.window_ms)
    except (RuntimeError, sqlite3.Error) as e:
        print("INSTRUMENT FAILED: %s" % e)
        return 2

    rows, famrows, total_us = present(d, agg, calls, a.top, a.window_ms, "fresh trace")
    summary = ["cell: %s" % key, "exe: %s" % a.exe, "sha256: %s" % C.sha256(a.exe),
               "profiler: %s -f rocpd --kernel-trace, %d requests x %d new tokens"
               % (a.rocprof, a.requests, a.max_new),
               "window: %s" % (("last %.0f ms" % a.window_ms) if a.window_ms else "whole run"),
               "", "%-44s %10s %7s %8s %9s" % ("kernel", "us", "share", "calls", "us/call")]
    for n, us, share, ncalls, per in rows:
        summary.append("%-44s %10.1f %6.1f%% %8d %9.2f" % (n[:44], us, share, ncalls, per))
    summary += ["", "by family:"]
    for n, us, share, ncalls, per in famrows:
        summary.append("%-44s %10.1f %6.1f%% %8d %9.2f" % (n[:44], us, share, ncalls, per))
    summary += ["", "A traced run is not a timing measurement: read shares and times, not rates."]
    fam = {f: c for f, (t, c) in
           ((f, (sum(ns for n, ns in agg.items() if family(n) == f),
                  sum(calls[n] for n in agg if family(n) == f)))
            for f in {family(n) for n in agg})}

    man = C.manifest("trace", key, exe=a.exe, exe_sha256=C.sha256(a.exe), model=a.model, kv=a.kv,
                     requests=a.requests, max_new=a.max_new, answered=len(dones),
                     window_ms=a.window_ms, kernel_time_us=total_us,
                     dispatches=sum(calls.values()),
                     kernels={n: {"us": us, "share": share, "calls": ncalls, "us_per_call": per}
                              for n, us, share, ncalls, per in rows},
                     families={n: {"us": us, "share": share, "calls": ncalls, "us_per_call": per}
                               for n, us, share, ncalls, per in famrows})
    C.write_run(d, man, summary)
    print("\nwrote %s/manifest.json and summary.txt" % d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
