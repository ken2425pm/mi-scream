#!/usr/bin/env python3
"""llama.cpp cross-reference for the 500+500 accuracy sets (gsm8k + mmlu).

Runs the same questions, `max_new` and answer extraction that `accuracy.py` scores, through
llama.cpp's `llama-server` raw `/completion` endpoint (temperature 0, seed 0, cache_prompt
off, gsm8k stop sequences identical to `regression.capture_oracle`). Prompts, extraction and
dataset keys are imported from the repo's own `tests/regression.py`, so a llama.cpp score
sits beside MI-Scream's on the same model, quant and cap.

Before sending a prompt it checks the engine and the model against the expected pins
(`--expect-*`, or the EXPECT_* block in llamacpp_crossref.sh): a mismatch prints
`MODEL/ENGINE MISMATCH: ...` / `REFUSING TO RUN` and exits 3. After the server is up (or
attached) the model it is serving is checked too (`/props`).

Per run it writes <results-dir>/<tag>-<UTC>/ with
  manifest.json       params, server command/version, identity, per-set score + timing
  summary.txt         human-readable score lines + the recorded MI-Scream reference
  answers_<set>.json  every answer text, extracted key, hit/miss, server timings
  server.log          llama-server stdout/stderr
and appends one row per run to <results-dir>/summary.jsonl (the cross-model table).
<results-dir> defaults to <repo>/results/llamacpp (gitignored, like the other instruments).

Normally run through llamacpp_crossref.sh, which owns the editable runtime parameters.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shlex
import statistics
import subprocess
import sys
import time
import urllib.request

import identity

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "/media/ken/data/llm/Qwen4-35B-A3B-UD-Q4_K_XL.gguf"
# same stop sequences as regression.capture_oracle (only gsm8k has any)
STOP = {"gsm8k": ["\n[Question]", "\nQ:"]}
SETS = ("gsm8k", "mmlu")
PLACEMENT_PATS = ("offloaded", "offloading", "buffer size", "KV self size", "n_ctx",
                  "model size", "type k", "type v", "split", "CPU_Mapped", "ROCm",
                  "backend", "layers to GPU")


def load_regression(tree: str):
    """Import the repo's tests/regression.py with its data dir pointed at that tree."""
    tests = os.path.join(tree, "tests")
    if not os.path.isdir(tests):
        raise SystemExit("no tests/ dir under --repo %s" % tree)
    os.environ["BASE"] = tree
    os.environ["TESTS"] = tests
    sys.path.insert(0, tests)
    import regression  # noqa: E402
    return regression


def post(port: int, path: str, payload=None, timeout: int = 60):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode()


def wait_ready(proc, logpath, port: int, timeout: int) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited rc=%s before ready; see %s"
                               % (proc.returncode, logpath))
        try:
            st, _ = post(port, "/health", timeout=5)
            if st == 200:
                return time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("llama-server not ready after %d s; see %s" % (timeout, logpath))


def placement_lines(logpath) -> list[str]:
    if not logpath.exists():
        return []
    keep = []
    for line in logpath.read_text(errors="replace").splitlines():
        if any(p in line for p in PLACEMENT_PATS):
            keep.append(line.rstrip())
    return keep[-24:]


def ref_text(refs: dict, name: str, score: int, n: int) -> str:
    r = refs.get(name)
    if not r:
        return ""
    base = "MI-Scream reference %s: %d/%d (%s)" % (name, r["score"], r["n"], r.get("note", ""))
    if r.get("n") != n:
        return base + " — this run is a %d-item subset, not comparable" % n
    return base + " — difference %+d" % (score - r["score"])


def parse_server_commit(lines: list[str]) -> str:
    m = re.search(r"commit ([0-9a-f]{7,40})", " ".join(lines))
    return m.group(1) if m else ""


def served_model_path(port: int, logpath) -> str | None:
    """The model the running server is actually serving: /props, else the load log line."""
    try:
        _, raw = post(port, "/props", timeout=30)
        pr = json.loads(raw)
        objs = [pr]
        if isinstance(pr, dict) and isinstance(pr.get("data"), dict):
            objs.insert(0, pr["data"])
        for o in objs:
            if isinstance(o, dict) and o.get("model_path"):
                return str(o["model_path"])
    except Exception:
        pass
    if logpath is not None and pathlib.Path(logpath).exists():
        for line in pathlib.Path(logpath).read_text(errors="replace").splitlines():
            m = re.search(r"loading model '([^']+)'", line)
            if m:
                return m.group(1)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="GGUF path")
    ap.add_argument("--server", default="/home/ken/llama.cpp/build/bin/llama-server")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--sets", default="gsm8k,mmlu")
    ap.add_argument("--items", type=int, default=0, help="items per set (0 = all 500)")
    ap.add_argument("--server-args", default="", help="extra llama-server flags (string)")
    ap.add_argument("--attach", action="store_true",
                    help="do not start a server; use one already listening on --port")
    ap.add_argument("--load-timeout", type=int, default=1800)
    ap.add_argument("--request-timeout", type=int, default=1800)
    ap.add_argument("--repo", default=str(REPO), help="MI-Scream tree holding tests/")
    ap.add_argument("--results-dir", default=str(REPO / "results" / "llamacpp"))
    ap.add_argument("--tag", default="", help="run-dir tag (default: model file stem)")
    ap.add_argument("--expect-exe", default="", help="path llama-server must resolve to")
    ap.add_argument("--expect-model", default="", help="path the model file must resolve to")
    ap.add_argument("--expect-arch", default="", help="GGUF general.architecture, e.g. qwen4exp")
    ap.add_argument("--expect-bytes", type=int, default=0, help="model file size in bytes (0=skip)")
    ap.add_argument("--expect-fingerprint", default="",
                    help="sha256 of size || first 64 MiB || last 64 MiB")
    ap.add_argument("--expect-sha256", default="", help="full file sha256 (slow; empty=skip)")
    ap.add_argument("--expect-server-commit", default="",
                    help="llama-server --version commit hash (7-40 hex)")
    ap.add_argument("--precheck", action="store_true",
                    help="run the identity checks only, print the verdict and exit (0/3)")
    a = ap.parse_args()

    sets = [s.strip() for s in a.sets.split(",") if s.strip()]
    for s in sets:
        if s not in SETS:
            ap.error("unknown set %r (choose from %s)" % (s, ", ".join(SETS)))

    # --- engine / model identity: refuse to run on anything but the expected ones ---
    try:
        ver = subprocess.run([a.server, "--version"], capture_output=True, text=True, timeout=60)
        server_version = (ver.stdout + ver.stderr).strip().splitlines()[:3]
    except Exception as e:  # noqa: BLE001
        server_version = ["unknown: %s" % e]
    server_commit = parse_server_commit(server_version)
    rc = identity.check(exe=a.server, model=a.model, expect_exe=a.expect_exe,
                        expect_model=a.expect_model, expect_arch=a.expect_arch,
                        expect_bytes=a.expect_bytes, expect_fingerprint=a.expect_fingerprint,
                        expect_sha256=a.expect_sha256)
    if rc:
        return rc
    print("identity: server %s  commit=%s  version=%s" % (
        a.server, server_commit or "unknown", " | ".join(server_version)), flush=True)
    if not any((a.expect_exe, a.expect_model, a.expect_arch, a.expect_bytes,
                a.expect_fingerprint, a.expect_sha256, a.expect_server_commit)):
        print("WARNING: no expected engine/model pinned (expect_* empty) — "
              "only the served path is checked", flush=True)
    if a.expect_server_commit and server_commit != a.expect_server_commit:
        print("MODEL/ENGINE MISMATCH: llama-server commit %r != expected %r"
              % (server_commit or "(unreadable)", a.expect_server_commit))
        print("REFUSING TO RUN: the engine or model being used does not match the expected one "
              "(edit the EXPECT_* block in llamacpp_crossref.sh, or unset the pins)")
        return 3
    if a.precheck:
        return 0

    ident = identity.gguf_identity(a.model)
    exe_sha = identity.sha256_file(a.server)
    R = load_regression(a.repo)
    results_root = pathlib.Path(a.results_dir)
    results_root.mkdir(parents=True, exist_ok=True)
    tag = a.tag or pathlib.Path(a.model).name.rsplit(".gguf", 1)[0]
    utc = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_dir = results_root / ("%s-%s" % (tag, utc))
    run_dir.mkdir(parents=True, exist_ok=True)
    print("run dir: %s" % run_dir, flush=True)

    cmd, proc, log = [], None, None
    st = {"rc": 2}
    try:
        if a.attach:
            print("attaching to server on 127.0.0.1:%d (not launched here)" % a.port, flush=True)
        else:
            cmd = [a.server, "-m", a.model, "--host", "127.0.0.1", "--port", str(a.port)]
            cmd += shlex.split(a.server_args)
            logpath = run_dir / "server.log"
            log = open(logpath, "w")
            print("launching: %s" % " ".join(shlex.quote(c) for c in cmd), flush=True)
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            load_s = wait_ready(proc, logpath, a.port, a.load_timeout)
            print("server ready in %.1f s" % load_s, flush=True)

        # the server actually listening must be serving the expected model file
        served = served_model_path(a.port, run_dir / "server.log")
        if served is None:
            print("MODEL/ENGINE MISMATCH: could not read the served model path from /props or "
                  "the server log")
            return 3
        if str(pathlib.Path(served).resolve()) != ident["path"]:
            print("MODEL/ENGINE MISMATCH: server is serving %s; expected %s" % (served, a.model))
            print("REFUSING TO RUN: the engine on port %d is not serving the expected model"
                  % a.port)
            return 3
        print("served model verified: %s" % served, flush=True)

        results = {}
        for name in sets:
            rows, max_new = R.load_set(name)
            if a.items:
                rows = rows[:a.items]
            t0 = time.time()
            hits, answers, dec = [], [], []
            for i, r in enumerate(rows):
                body = {"prompt": R.prompt(name, r), "n_predict": max_new,
                        "temperature": 0, "seed": 0, "cache_prompt": False}
                if name in STOP:
                    body["stop"] = STOP[name]
                _, raw = post(a.port, "/completion", body, timeout=a.request_timeout)
                resp = json.loads(raw)
                text = resp.get("content", "")
                tim = resp.get("timings", {})
                got, want = R.extract(name, text), R.dataset_key(name, i)
                ok = got == want
                hits.append(ok)
                answers.append({"i": i, "want": want, "got": got, "ok": ok,
                                "content": text, "timings": tim})
                if tim.get("predicted_per_second"):
                    dec.append(tim["predicted_per_second"])
                if (i + 1) % 25 == 0 or i + 1 == len(rows):
                    print("  %s %3d/%d  %4d correct  %6.1f tok/s  %5.0fs" % (
                        name, i + 1, len(rows), sum(hits),
                        dec[-1] if dec else 0.0, time.time() - t0), flush=True)
            wall = time.time() - t0
            n = len(rows)
            h = sum(hits)
            res = {"score": h, "n": n, "pct": round(100.0 * h / n, 1),
                   "wall_s": round(wall, 1),
                   "gen_tok_s_median": round(statistics.median(dec), 2) if dec else None,
                   "gen_tok_s_min": round(min(dec), 2) if dec else None,
                   "gen_tok_s_max": round(max(dec), 2) if dec else None,
                   "answers_file": "answers_%s.json" % name}
            (run_dir / res["answers_file"]).write_text(json.dumps(answers, indent=1) + "\n")
            results[name] = res
            print("%s: %d/%d (%.1f %%)  gen median %.1f tok/s  [%.1f s]" % (
                name, h, n, res["pct"], res["gen_tok_s_median"] or 0.0, res["wall_s"]),
                flush=True)

        refs = {}
        ref_path = pathlib.Path(a.repo) / "tools" / "bench" / "references.json"
        if ref_path.exists():
            refs = json.loads(ref_path.read_text()).get("accuracy", {})

        summary = ["run: %s" % run_dir.name,
                   "model: %s" % a.model,
                   "identity: exe_sha256=%s  arch=%s name=%s bytes=%d fp=%s served=%s"
                   % (exe_sha, ident["architecture"], ident["name"], ident["bytes"],
                      ident["fingerprint"], served),
                   "expect: model=%s arch=%s bytes=%d fp=%s server_commit=%s"
                   % (a.expect_model or "(unpinned)", a.expect_arch or "(unpinned)",
                      a.expect_bytes, a.expect_fingerprint or "(unpinned)",
                      a.expect_server_commit or "(unpinned)"),
                   "server: %s" % " | ".join(server_version),
                   "server args: %s" % (a.server_args or "(none)"),
                   "items per set: %s" % (a.items or "all (500)"),
                   ""]
        for name in sets:
            r = results[name]
            line = "%s: %d/%d (%.1f %%)  gen median %.1f tok/s  wall %.1f s" % (
                name, r["score"], r["n"], r["pct"], r["gen_tok_s_median"] or 0.0, r["wall_s"])
            summary.append(line)
            rt = ref_text(refs, name, r["score"], r["n"])
            if rt:
                summary.append("   " + rt)
            print(line)
            if rt:
                print("   " + rt)

        manifest = {
            "kind": "llamacpp-accuracy-500x500",
            "created_utc": utc,
            "model": a.model,
            "model_bytes": (os.path.getsize(a.model)
                            if not a.attach and pathlib.Path(a.model).exists() else None),
            "server": a.server,
            "server_sha256": exe_sha,
            "server_version": server_version,
            "server_commit": server_commit,
            "server_cmd": cmd,
            "server_args": a.server_args,
            "port": a.port,
            "identity": {
                "model": ident,
                "served_model_path": served,
                "expect": {"exe": a.expect_exe or None, "model": a.expect_model,
                           "arch": a.expect_arch, "bytes": a.expect_bytes,
                           "fingerprint": a.expect_fingerprint,
                           "sha256": a.expect_sha256 or None,
                           "server_commit": a.expect_server_commit},
            },
            "sets": results,
            "items_limit": a.items,
            "greedy": {"temperature": 0, "seed": 0, "cache_prompt": False, "stop": STOP},
            "repo": a.repo,
            "reattached": a.attach,
            "placement": placement_lines(run_dir / "server.log"),
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        (run_dir / "summary.txt").write_text("\n".join(summary) + "\n")

        row = {"utc": utc, "tag": tag, "model": a.model, "items": a.items or 500,
               "run_dir": str(run_dir)}
        for name in sets:
            r = results[name]
            row[name] = "%d/%d" % (r["score"], r["n"])
            row[name + "_pct"] = r["pct"]
            row[name + "_gen_tok_s"] = r["gen_tok_s_median"]
            row[name + "_wall_s"] = r["wall_s"]
        summary_jsonl = results_root / "summary.jsonl"
        with open(summary_jsonl, "a") as f:
            f.write(json.dumps(row) + "\n")

        print("\n--- all runs in %s ---" % summary_jsonl)
        print("%-34s %5s %-10s %6s %-10s %6s %8s" % (
            "tag", "items", "gsm8k", "%", "mmlu", "%", "gen t/s"))
        for l in summary_jsonl.read_text().splitlines():
            try:
                x = json.loads(l)
            except ValueError:
                continue
            g, m = x.get("gsm8k"), x.get("mmlu")
            print("%-34s %5s %-10s %6s %-10s %6s %8s" % (
                x.get("tag", "?")[:34], x.get("items", ""), g or "-",
                ("%.1f" % x["gsm8k_pct"]) if x.get("gsm8k_pct") is not None else "-", m or "-",
                ("%.1f" % x["mmlu_pct"]) if x.get("mmlu_pct") is not None else "-",
                ("%.1f" % x["gsm8k_gen_tok_s"]) if x.get("gsm8k_gen_tok_s") else "-"))
        print("\nwrote %s" % run_dir)
        st["rc"] = 0
    except Exception as e:  # noqa: BLE001
        print("INSTRUMENT FAILED: %s" % e, flush=True)
        st["rc"] = 2
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log is not None:
            log.close()
    return st["rc"]


if __name__ == "__main__":
    sys.exit(main())
