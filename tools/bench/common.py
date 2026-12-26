#!/usr/bin/env python3
"""common.py — shared pieces for the MI-Scream bench scripts.

Holds the things that must be identical across perf and accuracy so their records can be
joined and trusted: the power reading, the interactive proceed gate, the cell key, the run
directory layout, and the mi-scream driver itself (the engine speaks GEN/T/DONE on stdin).

Nothing here decides anything about pass or fail: a differing number is information, and the
scripts exit non-zero only when the instrument could not be run at all.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import threading
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"

# ---------------------------------------------------------------- power

def _hwmon_glob(sub):
    return sorted(pathlib.Path("/sys/class/drm").glob("card*/device/hwmon/hwmon*/" + sub))


def read_cap() -> list[int]:
    """The configured cap in W, per card, straight from sysfs (never recalled)."""
    out = []
    for p in _hwmon_glob("power1_cap"):
        try:
            out.append(int(p.read_text().strip()) // 1_000_000)
        except (OSError, ValueError):
            pass
    return out


def read_draw() -> list[float]:
    """Instantaneous package power in W, per card, via rocm-smi."""
    try:
        txt = subprocess.run(["/opt/rocm/bin/rocm-smi", "--showpower"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [float(x) for x in re.findall(r"Power \(W\): ([0-9.]+)", txt)]


def power_line() -> str:
    cap, draw = read_cap(), read_draw()
    return "cap %s W per card   draw now %s W" % (
        "/".join(str(c) for c in cap) or "?",
        "/".join("%.0f" % d for d in draw) or "?",
    )


# ---------------------------------------------------------------- measured state (per point)

def _hwmon_dirs() -> list[pathlib.Path]:
    """hwmon dirs of the cards that expose a power cap (the MI-25s; the display card has none)."""
    return [p.parent for p in _hwmon_glob("power1_cap")]


def read_sclk_mhz() -> list[float | None]:
    """Delivered sclk in MHz per card (hwmon `freq1_input`), not the pp_dpm_sclk state list."""
    out = []
    for hm in _hwmon_dirs():
        try:
            out.append(round(int((hm / "freq1_input").read_text().strip()) / 1e6, 1))
        except (OSError, ValueError):
            out.append(None)
    return out


def read_power_w() -> list[float | None]:
    """Package power in W per card (hwmon `power1_input`, uW)."""
    out = []
    for hm in _hwmon_dirs():
        try:
            out.append(round(int((hm / "power1_input").read_text().strip()) / 1e6, 1))
        except (OSError, ValueError):
            out.append(None)
    return out


def read_vram_mib() -> list[float | None]:
    """VRAM used per ROCm device index in MiB, via rocm-smi --showmeminfo vram. Best effort."""
    try:
        txt = subprocess.run(["/opt/rocm/bin/rocm-smi", "--showmeminfo", "vram"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    used = {int(g): int(b) for g, b in
            re.findall(r"GPU\[(\d+)\][^\n]*VRAM Total Used Memory \(B\): (\d+)", txt)}
    return [round(used[i] / 1048576.0, 1) if i in used else None for i in sorted(used)]


def read_state() -> dict:
    """The state a prefill point must be quoted with, read from sysfs (never recalled)."""
    return {"cap_w": read_cap(), "sclk_mhz": read_sclk_mhz(),
            "power_w": read_power_w(), "vram_used_mib": read_vram_mib()}


class HwmonSampler:
    """Sample sclk and package power on both cards every `interval` s while a run is in flight."""

    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples.append({"t": time.time(), "sclk_mhz": read_sclk_mhz(),
                                 "power_w": read_power_w()})
            time.sleep(self.interval)

    def start(self) -> "HwmonSampler":
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def stop(self) -> list[dict]:
        self._stop.set()
        if self._th:
            self._th.join()
        return self.samples


def window_stats(samples: list[dict], t0: float, t1: float, skip_s: float = 0.0) -> dict:
    """Per-card medians of sclk and power over samples in [t0 + skip_s, t1].

    A window shorter than the sample interval has no sample inside it; then the sample nearest
    the window's midpoint is used (marked `nearest: True`) rather than reporting nothing.
    """
    win = [s for s in samples if t0 + skip_s <= s["t"] <= t1]
    nearest = False
    if not win and samples and t1 >= t0:
        mid = 0.5 * (t0 + t1)
        win = [min(samples, key=lambda s: abs(s["t"] - mid))]
        nearest = True
    nc = len(win[0]["sclk_mhz"]) if win else 0
    out = {"samples": len(win), "nearest": nearest, "sclk_mhz": [], "power_w": []}
    for i in range(nc):
        v = [s["sclk_mhz"][i] for s in win if s["sclk_mhz"][i] is not None]
        out["sclk_mhz"].append(round(median(v), 1) if v else None)
        v = [s["power_w"][i] for s in win if s["power_w"][i] is not None]
        out["power_w"].append(round(median(v), 1) if v else None)
    return out


# ---------------------------------------------------------------- the proceed gate

def confirm(yes: bool, what: str, est_min: float | None = None) -> bool:
    """Print the power state and ask; --yes answers it, it does not hide it."""
    print(power_line())
    if est_min:
        print("about: %s   est %d min" % (what, round(est_min)))
    if yes:
        print("--yes given: proceeding without the question")
        return True
    try:
        ans = input("Proceed at this power level? [y/N/q] ").strip().lower()
    except EOFError:
        ans = "n"
    if ans in ("y", "yes"):
        return True
    print("stopped at your request. Nothing was run.")
    print("To change the cap first, e.g.:  sudo rocm-smi --setpoweroverdrive 75")
    return False


# ---------------------------------------------------------------- cell identity

KV_LABELS = ("F16", "INT8", "Q8_0")


def cell_key(engine: str, model: str, kv: str, cap: int) -> str:
    """engine/model-quant/KV/cap — the same key from both scripts, so rows can be joined."""
    if kv not in KV_LABELS:
        raise SystemExit("kv must be one of %s (got %r)" % (", ".join(KV_LABELS), kv))
    quant = model_quant(model)
    return "%s__%s__%s__%dW" % (engine, quant, kv, cap)


def model_quant(path: str) -> str:
    """The quantisation label as it appears in the model name (UD-Q4_K_XL, Q8_0, F16, ...)."""
    name = pathlib.Path(path).name
    m = re.search(r"(U?D?-?Q[0-9][A-Z0-9_]*|Q[0-9]_[A-Z0-9]+|F16|BF16)", name)
    return m.group(1) if m else name.rsplit(".", 1)[0]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo: pathlib.Path = REPO) -> tuple[str, str]:
    def g(*a):
        try:
            return subprocess.run(["git", "-C", str(repo), *a], capture_output=True,
                                  text=True, timeout=15).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""
    return g("rev-parse", "HEAD"), g("rev-parse", "--abbrev-ref", "HEAD")


def run_dir(kind: str, key: str) -> pathlib.Path:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = RESULTS / kind / key / stamp
    d.mkdir(parents=True, exist_ok=True)
    return d


def manifest(kind: str, key: str, **fields) -> dict:
    head, branch = git_head()
    m = {
        "kind": kind,
        "cell": key,
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "git_head": head,
        "git_branch": branch,
        "cap_w": read_cap(),
        "draw_w_at_start": read_draw(),
    }
    m["engine_env"] = {k: v for k, v in sorted(ENGINE_ENV.items()) if k in (
        "FNX_ROWS_W", "FNX_ROWS_WRB", "FNX_ROWS_BT", "FNX_FOLD", "FNX_KV8", "FNX_ARENA",
        "FNX_ROUND_MS", "FNX_CKPT_EVERY")}
    m.update(fields)
    return m


def write_run(d: pathlib.Path, man: dict, summary: list[str]) -> None:
    (d / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    (d / "summary.txt").write_text("\n".join(summary) + "\n")


# ---------------------------------------------------------------- the mi-scream driver

# The launch environment is the recorded protocol's (docs/NOTES_QWEN4_35B_A3B_GFX900.md +
# run/armb-chunked.sh): changing it changes the numbers, so it lives here once and any
# override is visible in the manifest.
ENGINE_ENV = {
    "FNX_ARENA": "1", "FNX_ARENA_RESERVE_MIB": "512", "FNX_KV8": "1", "FNX_CKPTS": "12",
    "FNX_CKPT_EVERY": "16384", "FNX_CLOCK_K": "3", "FNX_COPY_BLOCKS": "16",
    "FNX_COPY_THREADS": "256", "FNX_DMA_SPLIT": "2", "FNX_DRAFT_CALL_MS": "1.5",
    "FNX_DRAFT_MIN_P": "0.7", "FNX_DRAFT_ROW_MS": "10", "FNX_EXPERT_RAM_GIB": "0",
    "FNX_FOLD": "7", "FNX_HC1": "5", "FNX_MTP_NORM_STREAMS": "1", "FNX_NUMA_RING": "0",
    "FNX_P100_ATTN_DEC": "1", "FNX_P100_DMA": "0", "FNX_PF_ATTN_DEC": "0",
    "FNX_PF_CONV": "3", "FNX_PF_F16ACC": "1", "FNX_PF_GDN_CHUNK": "0", "FNX_PF_JOBV": "6",
    "FNX_PF_LEND": "0", "FNX_PF_MOE_Q8": "0", "FNX_PF_PASS": "4", "FNX_PF_PREP": "1",
    "FNX_PF_SP": "1", "FNX_PF_GATHER": "ring", "FNX_HC_VEC": "1", "FNX_HC_DOWN_SOL": "1", "FNX_PF_SOL": "3", "FNX_PF_STAGE_ALL": "0", "FNX_PF_STAGE_MIB": "1024",
    "FNX_PF_STAGE_ROWS": "256", "FNX_PF_STAGE_USED": "768", "FNX_PF_TAIL_MIB": "4096",
    "FNX_PREFETCH": "1", "FNX_PREFETCH_MIN_T": "2", "FNX_PREFETCH_WANT": "2", "FNX_PROF": "0",
    "FNX_QSA_SEL": "1", "FNX_QSA_STAGE": "1", "FNX_QSA_TILE": "1", "FNX_READ_WINDOWS": "144",
    "FNX_ROUND_MS": "27", "FNX_ROUTE_PRIOR": "0", "FNX_ROWS_BT": "128", "FNX_ROWS_G1": "4",
    # The recorded protocol's expert-row path. Omitting it (as this file did until 2026-12-12) silently
    # runs the slow default: measured 64.11 tok/s against 92.23 with it, same binary, same cap.
    "FNX_ROWS_W": "1", "FNX_ROWS_WRB": "16",
    "FNX_SH_IN": "0",
}


def kv_env(kv: str) -> dict:
    """The engine's spelling of the KV dtype, behind the normalised label."""
    return {"F16": {"FNX_KV8": "0"}, "INT8": {"FNX_KV8": "1"}, "Q8_0": {"FNX_KV8": "1"}}[kv]


DEFAULT_MODEL = "/media/ken/data/llm/Qwen4-35B-A3B-UD-Q4_K_XL.gguf"


class MiScream:
    """One engine invocation: feed GEN lines, get T/DONE lines back."""

    def __init__(self, exe: str, model: str = DEFAULT_MODEL, kv: str = "INT8", timeout: int = 7200):
        self.exe, self.model, self.kv, self.timeout = exe, model, kv, timeout

    def argv(self) -> list[str]:
        return [self.exe, "--serve", "--native", self.model, "--mtp", "nextn",
                "--draft-vocab", str(REPO / "engine/data/draft_vocab_sl.bin"),
                "--max-context", "32768", "--spec", "4", "--lookup", "15",
                "--conversation-cache-mib", "4000", "--batch", "1"]

    def env(self) -> dict:
        e = dict(os.environ)
        e.update(ENGINE_ENV)
        e.update(kv_env(self.kv))
        e["FNX_EXPERT_PROFILE"] = str(REPO / "engine/data/expert-routes-q35.bin")
        e["LD_LIBRARY_PATH"] = "/opt/rocm/lib:" + e.get("LD_LIBRARY_PATH", "")
        return e

    DONE_NAMES = ("generated", "prompt_tokens", "prompt_ms", "decode_ms", "finish",
                  "drafts_accepted", "drafts_offered", "reused")

    @classmethod
    def _done_record(cls, line: str, cur: dict | None) -> dict:
        # positional, engine-side: DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms>
        #                             <finish> <drafts_accepted> <drafts_offered> <reused>
        f = line.split()[1:]
        rec = {}
        for name, v in zip(cls.DONE_NAMES, f):
            if name == "finish":
                rec[name] = v
            else:
                try:
                    rec[name] = int(v)
                except ValueError:
                    rec[name] = float(v)
        for name in cls.DONE_NAMES:
            rec.setdefault(name, 0 if name != "finish" else "")
        rec["tokens"] = (cur or {}).get("tokens", [])
        return rec

    def run(self, gen_lines: list[str], cwd: pathlib.Path | None = None):
        """Returns (records, raw_stdout). Raises RuntimeError if the engine never answered."""
        stdin = "\n".join(gen_lines) + "\n"
        p = subprocess.run(self.argv(), input=stdin, capture_output=True, text=True,
                           env=self.env(), cwd=str(cwd or REPO / "engine"), timeout=self.timeout)
        recs, cur = [], None
        for line in p.stdout.splitlines():
            if line.startswith("T "):
                if cur is None:
                    cur = {"tokens": []}
                cur["tokens"].append(int(line.split()[1]))
            elif line.startswith("DONE "):
                recs.append(self._done_record(line, cur))
                cur = None
            elif line.startswith("ERR"):
                raise RuntimeError("engine error: " + line)
        if not recs:
            raise RuntimeError("engine produced no DONE lines (exit %d); tail: %s"
                               % (p.returncode, (p.stdout or p.stderr)[-400:]))
        return recs, p.stdout

    def run_sampled(self, gen_lines: list[str], interval: float = 0.25,
                    cwd: pathlib.Path | None = None):
        """run() with hwmon sampling. Returns (records, raw_stdout, samples); each record
        carries t_done (epoch s, when its DONE line was read) so the prompt window
        [t_done - decode_ms - prompt_ms, t_done - decode_ms] can be cut from the samples.
        """
        stdin = "\n".join(gen_lines) + "\n"
        p = subprocess.Popen(self.argv(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=self.env(),
                             cwd=str(cwd or REPO / "engine"))
        sampler = HwmonSampler(interval).start()
        out_lines, err_tail = [], []

        def rd_out():
            for line in p.stdout:
                out_lines.append((time.time(), line.rstrip("\n")))

        def rd_err():
            for line in p.stderr:
                err_tail.append(line)
                if len(err_tail) > 200:
                    del err_tail[:100]

        def wr_in():
            p.stdin.write(stdin)
            p.stdin.close()

        th_i = threading.Thread(target=wr_in, daemon=True)
        th_o = threading.Thread(target=rd_out, daemon=True)
        th_e = threading.Thread(target=rd_err, daemon=True)
        th_i.start(); th_o.start(); th_e.start()
        try:
            rc = p.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait(); sampler.stop()
            raise RuntimeError("engine timed out after %d s" % self.timeout)
        th_i.join(); th_o.join(); th_e.join()
        samples = sampler.stop()
        recs, cur = [], None
        for t, line in out_lines:
            if line.startswith("T "):
                if cur is None:
                    cur = {"tokens": []}
                cur["tokens"].append(int(line.split()[1]))
            elif line.startswith("DONE "):
                rec = self._done_record(line, cur)
                rec["t_done"] = t
                recs.append(rec)
                cur = None
            elif line.startswith("ERR"):
                raise RuntimeError("engine error: " + line)
        if not recs:
            raise RuntimeError("engine produced no DONE lines (exit %d); tail: %s"
                               % (rc, ("\n".join(l for _, l in out_lines) or "".join(err_tail))[-400:]))
        return recs, "\n".join(l for _, l in out_lines), samples


def tokenize(text: str, tok_bin: str, model: str) -> list[int]:
    """Prompt ids through the same llama-tokenize the regression harness uses."""
    out = subprocess.run([tok_bin, "-m", model, "-p", text, "--ids"],
                         capture_output=True, text=True, check=True).stdout
    return [int(x) for x in out.strip().splitlines()[-1].strip("[]").split(",")]


def toks_per_s(rec: dict) -> float:
    return rec["generated"] / (rec["decode_ms"] / 1000.0) if rec.get("decode_ms") else 0.0


def median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
