#!/usr/bin/env python3
"""niah.py — needle-in-a-haystack and multi-hop retrieval for the long-context ladder.

The instrument the ladder card (t_6cad72f1) needs: a real retrieval test at depth, not a
token-hash comparison against 32K. **One engine load per context length** serves every depth
cell, so a 4-length x 5-depth sweep is 4 loads, not 20.

    niah.py --exe <path> --lengths 131072,262144,524288,1048576 --depths 0,20,50,80,100 \
            [--hop 1|3] [--max-context N] [--kv INT8] [--yes]

Design notes that are not obvious:

- **Scoring is in token space.** The engine returns generated token IDs and no text, so the
  expected answer is tokenised once and matched as a contiguous subsequence of the generated
  IDs, with a few tokenisation variants tolerated. Exact match, temperature 0.
- **The haystack is real prose**, Project Gutenberg public domain, pinned by sha256 in
  `/media/ken/data/scratch/niah-corpus/manifest.tsv`. Repeated filler is exploitable and is
  deliberately not used. Duplicate works are excluded (one novel existed as two scans).
- **`--max-context` is a serve parameter, not a prompt length.** The base MiScream class
  hardcodes 32768; this file overrides it, and defaults to the largest requested length.
- A length the corpus cannot fill, or the engine cannot be configured for, is recorded as a
  `corpus-short` / `context-short` row rather than crashing the sweep.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

# This bench tree may predate the FNX_ROWS_W fix (t_e94cf279 / t_fbbd5f21): common.env() merges
# ENGINE_ENV over os.environ but does not define these keys, so exporting them here is what puts
# the engine on its shipped expert-row path. Without them every cell measures the slow path.
# main's harness owns these (ENGINE_ENV, landed in 2e960f3) and merges them OVER os.environ, so this
# block only reports what is in force; it does not need to set anything. On a pre-fix tree it does.
from common import ENGINE_ENV as _ENV  # noqa: E402
SWITCH_KEYS = ("FNX_ROWS_W", "FNX_ROWS_WRB", "FNX_FOLD", "FNX_FOLD_ALL")
SHIPPED_SWITCHES = {k: _ENV[k] for k in SWITCH_KEYS if k in _ENV}
for _k, _v in {"FNX_ROWS_W": "1", "FNX_ROWS_WRB": "16", "FNX_FOLD_ALL": "1"}.items():
    os.environ.setdefault(_k, _v)

# Overridable with --corpus / --profile: these defaults are the paths on PER720, where the
# measurements were taken. Published so the run is reproducible; point them at your own tree.
CORPUS = pathlib.Path("/media/ken/data/scratch/niah-corpus")
TOKENIZER = "/home/ken/llama.cpp/build/bin/llama-tokenize"


# ---------------------------------------------------------------- tokens

def tok_ids(model: str, text: str, cache_dir: pathlib.Path | None = None, tag: str | None = None):
    """Token ids for a string, optionally cached. --no-bos so fragments concatenate cleanly."""
    if cache_dir and tag:
        # the tag alone is not a cache key: two different questions under the same (length, depth)
        # tag collide, and a stale entry silently replays the old prompt (found 2026-12-12 — the
        # same generated ids reappeared after a prompt rewrite)
        digest = hashlib.sha1((text or "").encode()).hexdigest()[:10]
        cf = cache_dir / f"{tag}-{digest}.ids.json"
        if cf.exists():
            return json.loads(cf.read_text())
    out = subprocess.run([TOKENIZER, "-m", model, "-p", text, "--ids", "--no-bos"],
                         capture_output=True, text=True, check=True).stdout
    ids = json.loads("[" + out.strip().strip("[]") + "]")
    if cache_dir and tag:
        cf.write_text(json.dumps(ids))
    return ids


def _strip_gutenberg(txt: str) -> str:
    start, end = txt.find("*** START OF"), txt.find("*** END OF")
    if start != -1:
        nl = txt.find("\n", start)
        txt = txt[nl + 1:] if nl != -1 else txt[start:]
    if end != -1:
        txt = txt[:end]
    return txt


def load_haystack(model: str, cache_dir: pathlib.Path):
    """Tokenise every pinned work once, cache it, concatenate into one haystack."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = [l.split("\t") for l in (CORPUS / "manifest.tsv").read_text().splitlines() if l.strip()]
    ids, total = [], 0
    for gid, title, nbytes, sha, *_ in rows:
        cf = cache_dir / f"work-{gid}-{sha[:12]}.ids.json"
        if cf.exists():
            w = json.loads(cf.read_text())
        else:
            src = CORPUS / "works" / f"pg{gid}.txt"
            if not src.exists():
                print(f"  corpus: missing {src.name}, skipped", file=sys.stderr)
                continue
            tmp = cache_dir / f"pg{gid}.clean.txt"
            tmp.write_text(_strip_gutenberg(src.read_text(encoding="utf-8", errors="replace")),
                           encoding="utf-8")
            w = tok_ids(model, None, None) if False else json.loads("[" + subprocess.run(
                [TOKENIZER, "-m", model, "-f", str(tmp), "--ids", "--no-bos"],
                capture_output=True, text=True, check=True).stdout.strip().strip("[]") + "]")
            tmp.unlink(missing_ok=True)
            cf.write_text(json.dumps(w))
        ids.extend(w); total += len(w)
        print(f"  corpus: {title[:46]:46s} {len(w):>9d} tok", file=sys.stderr)
    print(f"  corpus: {len(rows)} works, {total} tokens available", file=sys.stderr)
    return ids


# ---------------------------------------------------------------- needles

COLOURS = [
    "crimson", "ochre", "viridian", "cerulean", "saffron", "umber", "gamboge", "celadon",
    "vermilion", "indigo", "amber", "beryl", "carmine", "cobalt", "cyan", "dun",
    "ecru", "feldgrau", "fuchsia", "glaucous", "heliotrope", "incarnadine", "jade", "khaki",
    "lilac", "magenta", "maroon", "mazarine", "minium", "myrtle", "olive", "orpiment",
    "puce", "russet", "salvia", "sepia", "sienna", "sinopia", "smalt", "teal",
    "terracotta", "topaz", "turquoise", "ultramarine", "verdigris", "violet", "watchet", "wenge",
    "xanadu", "zaffre", "auburn", "azure", "beige", "bistre", "burgundy", "citrine",
    "damson", "emerald", "fallow", "granite", "hyacinth", "ivory", "jet", "kermes",
]


def make_case(rng: random.Random, hops: int):
    """(facts, question, expected answer string). Multi-hop chains re-designations."""
    cols = rng.sample(COLOURS, hops)
    code = f"{rng.randint(1000, 9999)}-{chr(rng.randint(65, 90))}{chr(rng.randint(65, 90))}"
    if hops == 1:
        # bare question: the prompt wrapper adds "Question:" and the answer cue exactly once
        return ([f"The vault access code for the {cols[0]} deposit box is {code}."],
                f"what is the vault access code for the {cols[0]} deposit box?", code)
    facts = [f"The {cols[i]} deposit box was re-designated as the {cols[i+1]} deposit box in the "
             f"{1990+i} revision of the ledger." for i in range(hops - 1)]
    facts.append(f"The vault access code for the {cols[-1]} deposit box is {code}.")
    return (facts,
            f"following the ledger's re-designations, what is the vault access code for the "
            f"deposit box that began as the {cols[0]} deposit box?",
            code)


def make_multi(rng: random.Random, n: int):
    """N independent facts, N distinct answers. The multi-key NIAH form.

    Distinct from the hop chain: nothing links these, so the model has to retrieve *all* of them
    and the failure mode is "found the first, missed the rest", which a single needle cannot show.
    """
    if n > len(COLOURS):
        raise ValueError(f"{n} needles needs {n} distinct labels but only {len(COLOURS)} exist; "
                         f"extend COLOURS (they must stay distinct so k/N counts real retrievals)")
    cols = rng.sample(COLOURS, n)
    pairs = [(c, f"{rng.randint(1000, 9999)}-{chr(rng.randint(65, 90))}{chr(rng.randint(65, 90))}")
             for c in cols]
    facts = [f"The vault access code for the {c} deposit box is {code}." for c, code in pairs]
    listing = ", ".join(c for c, _ in pairs)
    question = (f"list the vault access codes for the {listing} deposit boxes, in that order, "
                f"separated by commas")
    return facts, question, [code for _, code in pairs]


def detok_text(toks, model_path):
    """Decode generated ids for the record. A FAIL that does not carry its own output cannot be
    diagnosed (or told apart from a scoring bug), so every cell keeps the text that produced it."""
    import shutil, subprocess
    exe = shutil.which("detok") or str(pathlib.Path(__file__).with_name("detok"))
    if not toks or not pathlib.Path(exe).exists():
        return None
    try:
        r = subprocess.run([exe, model_path] + [str(t) for t in toks],
                           capture_output=True, text=True, timeout=120)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def plant(hay, facts, depths, model, cache_dir, tag):
    out = list(hay); placed = []
    for i, (fact, d) in enumerate(zip(facts, depths)):
        fid = tok_ids(model, fact, cache_dir, f"needle-{tag}-{i}")
        pos = min(len(out), max(0, int(round(d / 100.0 * len(out)))))
        out[pos:pos] = fid
        placed.append(pos)
    return out, placed


# ---------------------------------------------------------------- scoring

def score(expected: str, gen_ids, model, cache_dir) -> tuple[bool, dict]:
    """Exact match in token space, tolerating leading-space / trailing-period variants."""
    variants = {}
    for label, text in (("plain", expected), ("space", " " + expected),
                        ("period", expected + "."), ("space_period", " " + expected + ".")):
        variants[label] = tok_ids(model, text, cache_dir, f"exp-{label}-{expected}")
    for label, exp in variants.items():
        n = len(exp)
        for i in range(0, max(1, len(gen_ids) - n + 1)):
            if gen_ids[i:i + n] == exp:
                return True, {"variant": label, "at": i}
    return False, {"variant": None, "first": gen_ids[:12]}


PROFILE = pathlib.Path("/media/ken/data/scratch/mi-scream/data/profile.json")


def set_profile_context(ctx: int):
    """Point the launcher config's --max-context at the rung being exercised.

    The instrument serves the engine directly, so this is not what makes the run work; it is what
    keeps the recorded config honest, because a config saying 786432 beside a 131072 run is how a
    stale context figure gets quoted later. Original is preserved in profile.json.orig-context.
    """
    if not PROFILE.exists():
        return None
    try:
        raw = PROFILE.read_text()
        d = json.loads(raw)
        args = d.get("args") or []
        if "--max-context" not in args:
            return None
        i = args.index("--max-context")
        if args[i + 1] == str(ctx):
            return ctx
        bak = PROFILE.with_suffix(".json.orig-context")
        if not bak.exists():
            bak.write_text(raw)
        args[i + 1] = str(ctx)
        PROFILE.write_text(json.dumps(d, indent=1) + "\n")
        return ctx
    except Exception as e:  # never let a config edit break a measurement run
        print(f"  (profile.json not updated: {e})", file=sys.stderr)
        return None


class Engine(C.MiScream):
    """common.MiScream with a settable --max-context (the base class hardcodes 32768)."""

    def __init__(self, exe, model, kv, max_context):
        super().__init__(exe, model, kv)
        self.max_context = max_context

    def argv(self):
        a = super().argv()
        a[a.index("--max-context") + 1] = str(self.max_context)
        return a


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--corpus", default=None,
                    help="directory holding manifest.tsv and works/ (default: this box's corpus)")
    ap.add_argument("--profile", default=None,
                    help="engine profile json whose max-context is set per rung "
                         "(default: <repo>/data/profile.json)")
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--kv", default="INT8", choices=C.KV_LABELS)
    ap.add_argument("--lengths", default="131072,262144,524288,1048576")
    ap.add_argument("--depths", default="0,20,50,80,100")
    ap.add_argument("--hop", type=int, default=1, choices=(1, 3),
                    help="1 = single fact, 3 = linked chain")
    ap.add_argument("--needles", type=int, default=1,
                    help="N independent needles with N answers (multi-key NIAH); overrides --hop")
    ap.add_argument("--max-context", type=int, default=None,
                    help="override for every rung; by default each rung is served at its own "
                         "length + reserve, so the config matches the step being exercised")
    ap.add_argument("--max-new", type=int, default=None,
                    help="default 16 for one answer, 32/needle for multi-key (codes plus commas)")
    ap.add_argument("--rope-limit", type=int, default=1048576,
                    help="the model's trained rotary length (GGUF context_length); refused beyond it")
    ap.add_argument("--ctx-cap", type=int, default=None,
                    help="practical serve ceiling (K/V pool), e.g. 786432 for 768K here; the served "
                         "context is never allowed above min(rope-limit, ctx-cap)")
    ap.add_argument("--reserve", type=int, default=2048, help="tokens kept free for question+answer")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep-going", action="store_true",
                    help="continue past a failing rung; default is to stop at the first failure so "
                         "the defect is examined before any GPU time is spent above it")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    global CORPUS, PROFILE
    if a.corpus:
        CORPUS = pathlib.Path(a.corpus)
    if a.profile:
        PROFILE = pathlib.Path(a.profile)
    if a.max_new is None:
        # ~10 tokens per code on the measured output; 16/needle leaves ~60% headroom over the full
        # list while halving the waste when the model loops its answer (observed at 50 needles:
        # 139 codes emitted for 50 expected, 3-4x repetition)
        a.max_new = 16 if a.needles <= 1 else max(64, 16 * a.needles)
    lengths = [int(x) for x in a.lengths.split(",") if x.strip()]
    depths = [float(x) for x in a.depths.split(",") if x.strip()]
    # Per-rung by default: serving 1M for a 128K cell would test a configuration the step does not
    # exercise. --max-context pins one value for every rung when that is what is wanted.
    pinned_context = a.max_context

    print(f"niah: hop={a.hop} lengths={lengths} depths={depths} "
          f"max-context={'pinned ' + str(pinned_context) if pinned_context else 'per-rung'}", file=sys.stderr)
    print("engine switches: " + " ".join(f"{k}={v}" for k, v in SHIPPED_SWITCHES.items()), file=sys.stderr)
    if not C.confirm(a.yes, f"niah hop={a.hop}: {len(lengths)} loads x {len(depths)} cells"):
        return 0

    cache_dir = HERE.parent.parent / "results" / "niah-cache"
    hay = load_haystack(a.model, cache_dir)
    key = C.cell_key("niah%d" % a.hop, a.model, a.kv, (C.read_cap() or [0])[0])
    outdir = C.run_dir("niah", key)
    print("run dir: %s" % outdir)

    # the per-rung value is set on drv inside the loop; this initial value only has to be
    # something valid for the constructor
    rows, drv = [], Engine(a.exe, a.model, a.kv, pinned_context or (lengths[0] + a.reserve))
    for L in lengths:
        L_req = L          # the rung as asked for; L becomes the effective length if clamped
        # The serve context must hold the haystack AND the needle block AND the whole answer.
        # Sizing it for the prompt alone let a 50-needle cell overrun and the engine refused
        # ("prompt + max_new exceed the context", 2026-12-13).
        reserve_eff = a.reserve + a.max_new + 24 * max(a.needles, 1) + 64
        if L + reserve_eff > len(hay):
            print(f"\n== {L} == corpus short ({len(hay)} tok available) - NOT RUN", file=sys.stderr)
            rows.append({"length": L, "status": "corpus-short", "have": len(hay)}); continue
        # The rotary limit is a hard model property: asking for context beyond it is refused at
        # request time ("past the 1048576 the rotary covers"), so the top rung is the largest
        # haystack that still leaves room for the question inside --rope-limit.
        ceiling = min(a.rope_limit, a.ctx_cap) if a.ctx_cap else a.rope_limit
        ctx = min(pinned_context or (L + reserve_eff), ceiling)
        if L + reserve_eff > ctx:
            L_eff = max(1024, ctx - reserve_eff)
            print(f"  rung {L_req} clamped to {L_eff} haystack tokens so the prompt fits the "
                  f"ceiling {min(a.rope_limit, a.ctx_cap) if a.ctx_cap else a.rope_limit} "
                  f"(rope-limit {a.rope_limit}"
                  f"{', ctx-cap %d' % a.ctx_cap if a.ctx_cap else ''})", file=sys.stderr)
            L = L_eff
            base = hay[:L]
        if L + a.reserve > ctx:
            print(f"\n== {L} == exceeds --max-context {ctx} - NOT RUN", file=sys.stderr)
            rows.append({"length": L, "status": "context-short", "max_context": ctx}); continue
        drv.max_context = ctx
        profile_note = set_profile_context(ctx)
        print(f"  serving --max-context {ctx} (config {'->' if profile_note else 'unchanged by'} "
              f"{profile_note or 'this instrument'})", file=sys.stderr)

        base = hay[:L]
        # Single-needle mode sweeps --depths; multi-key mode uses --depths as the positions of the
        # N needles and produces one cell per rung (all needles in the same prompt).
        if a.needles > 1:
            nd = (depths if len(depths) == a.needles
                  else [round((i + 0.5) * 100.0 / a.needles, 1) for i in range(a.needles)])
            plan = [(None, nd)]
        else:
            plan = [(d, None) for d in depths]
        print(f"\n== {L} tokens ({len(plan)} cells in one load"
              f"{', %d needles each' % a.needles if a.needles > 1 else ''}) ==", file=sys.stderr)
        cells, gens = [], []
        for dpt, nd_positions in plan:
            rng = random.Random(a.seed * 1000003 + L * 101 + int(dpt or 0))
            if a.needles > 1:
                facts, question, expected_list = make_multi(rng, a.needles)
                expected = expected_list
                ds = nd_positions
                label = "multi%d" % a.needles
            else:
                facts, question, expected = make_case(rng, a.hop)
                expected_list = None
                ds = [dpt] if a.hop == 1 else [min(100.0, dpt + i * 60.0 / (a.hop - 1))
                                               for i in range(a.hop)]
                label = str(int(dpt))
            # Prompt shape matters more than length on this engine: with no separator the model
            # continued the prose instead of answering (probe_fmt.py, 2026-12-12). Variant C --
            # an explicit <document> block plus an "Answer with only the code" cue -- retrieves.
            pre = tok_ids(a.model, "Read the document below, then answer the question at the end.\n\n"
                                   "<document>\n", cache_dir, "wrap-pre")
            post = tok_ids(a.model, "\n</document>\n\nQuestion: " + question +
                                   "\nAnswer with only the code:", cache_dir, f"q-{L}-{label}")
            # Room for the answer as well as the prompt. A 50-needle cell needs ~1600 tokens of
            # generation; sizing the serve context for the prompt alone overruns it and the engine
            # refuses ("prompt + max_new exceed the context", 2026-12-13). Shrink the haystack --
            # never the answer budget -- until both fit.
            body, placed = plant(hay[:L], facts, ds, a.model, cache_dir, f"{L}-{label}")
            prompt = pre + body + post
            # Hard guard, operator rule: the test must fit strictly inside the served context. If it
            # does not, the cell is void rather than sent -- the engine's own refusal is the evidence
            # that this must be checked here ("context N is past the M the rotary covers").
            if len(prompt) + a.max_new > ctx:
                print(f"  cell {label:>7}  VOID: prompt {len(prompt)} + max_new {a.max_new} "
                      f"> context {ctx}",
                      file=sys.stderr)
                cells.append({"length": L, "depth": dpt, "expected": expected,
                              "status": "prompt-exceeds-context",
                              "prompt_len": len(prompt), "context": ctx})
                continue
            cells.append({"length": L, "requested_length": L_req, "depth": dpt,
                          "needle_depths": ds, "expected": expected,
                          "expected_list": expected_list, "facts_at": placed,
                          "prompt_len": len(prompt)})
            gens.append("GEN %d seed=0 temperature=0 %s" % (a.max_new, ",".join(map(str, prompt))))

        t0 = time.time()
        try:
            try:
                recs, _raw = drv.run(gens)
            except RuntimeError as e:
                if "instantiate" not in str(e) or "memory" not in str(e).lower():
                    raise
                print("  instantiate OOM (VRAM teardown race?) - waiting 45 s and retrying once",
                      file=sys.stderr)
                time.sleep(45)
                recs, _raw = drv.run(gens)
        except Exception as e:
            for c in cells:
                c.update(status="ERROR: %s" % e); rows.append(c)
            print(f"  load/run failed: {e}", file=sys.stderr); continue
        elapsed = round(time.time() - t0, 1)

        for cell, rec in zip(cells, recs):
            toks = rec.get("tokens", [])
            if cell.get("expected_list"):
                found = {c: score(c, toks, a.model, cache_dir)[0] for c in cell["expected_list"]}
                k, n = sum(found.values()), len(found)
                ok, info = (k == n), {"found": found, "k": k, "n": n}
            else:
                ok, info = score(cell["expected"], toks, a.model, cache_dir)
            # the engine reports prompt_ms/decode_ms per request; persist them or the prefill speed
            # is unrecoverable afterwards (it was, for the whole first series -- wall time is not
            # prefill: it also contains the decode and the load)
            _pm, _dm = rec.get("prompt_ms"), rec.get("decode_ms")
            cell.update(prompt_ms=_pm, decode_ms=_dm,
                        prefill_tps=(rec.get("prompt_tokens", 0) / (_pm / 1000.0)) if _pm else None,
                        decode_tps=(rec.get("generated", 0) / (_dm / 1000.0)) if _dm else None,
                        tokens=toks, answer=detok_text(toks, a.model),
                        status="ok", correct=ok, match=info, generated=rec.get("generated"),
                        prompt_tokens=rec.get("prompt_tokens"), finish=rec.get("finish"),
                        drafts=[rec.get("drafts_accepted", 0), rec.get("drafts_offered", 0)],
                        seconds=elapsed)
            rows.append(cell)
            tag = ("needles %s" % ",".join("%.0f" % d for d in cell.get("needle_depths") or [])
                   if cell.get("depth") is None else "depth %5.0f%%" % cell["depth"])
            print(f"  {tag}  {'PASS' if ok else 'FAIL'}  "
                  f"exp={cell['expected']!r} toklen={cell['prompt_len']}  "
                  f"got={str(info.get('first', info.get('variant')))[:44]}", file=sys.stderr)

        # Stop-on-failure (operator rule): a failing rung is examined before any time is spent on
        # the rung above it — a harness defect reproduces at every length, so climbing hides it.
        # A MISS is data: a needle dropped at depth is exactly what this instrument measures, so
        # it never stops the ladder. A FAILURE is an instrument/engine defect (no scored result:
        # error, VOID, corpus short) and does stop it, because evidence from above it would be
        # meaningless. (operator, 2026-12-13)
        bad = [c for c in cells if c.get("status") != "ok"]
        misses = [c for c in cells if c.get("status") == "ok" and not c.get("correct")]
        if misses:
            k = sum(c["match"].get("k", 0) for c in misses)
            n = sum(c["match"].get("n", 0) for c in misses)
            print(f"  (misses at {L}: {n - k} of {n} needles not retrieved - recorded, climbing on)",
                  file=sys.stderr)
        if bad and not a.keep_going:
            print(f"\nSTOPPING at {L}: {len(bad)} cell(s) produced no result "
                  f"({bad[0].get('status')}). Instrument/engine failure, not a miss — "
                  f"examine before climbing (rerun with --keep-going to override).", file=sys.stderr)
            done = {c.get("requested_length", c["length"]) for c in cells}
            for L2 in lengths:
                if L2 not in done:
                    rows.append({"length": L2, "status": "stopped-after-failure-at-%d" % L})
            break

    if a.needles > 1:
        print("\n  multi-key NIAH (k of N retrieved, all must match to pass)")
        for L in lengths:
            c = next((r for r in rows if r.get("requested_length", r.get("length")) == L
                      and r.get("status") == "ok"), None)
            if c is None:
                print(f"{L:>10d} tok   (no result)")
            else:
                print(f"{L:>10d} tok   {c['match']['k']}/{c['match']['n']}"
                      f"   {'PASS' if c.get('correct') else 'FAIL'}")
        print("\n              " + "".join(f"{x:>9.0f}%" for x in depths))
    else:
        print("\n              " + "".join(f"{x:>9.0f}%" for x in depths))
    for L in lengths:
        line = f"{L:>10d} tok "
        for x in depths:
            c = next((r for r in rows if r.get("requested_length", r.get("length")) == L
                      and r.get("depth") == x), None)
            if c is None:
                line += f"{'-':>10s}"
            elif c["status"] == "ok":
                line += f"{'PASS' if c.get('correct') else 'fail':>10s}"
            else:
                line += f"{c['status'].split(':')[0][:9]:>10s}"
        print(line)

    C.write_run(outdir, C.manifest("niah", key, exe=a.exe, exe_sha256=C.sha256(a.exe),
                                   model=a.model, kv=a.kv, hop=a.hop, lengths=lengths,
                                   depths=depths, max_context=pinned_context or "per-rung",
                                   switches=SHIPPED_SWITCHES, corpus_tokens=len(hay)),
                ["cell: %s" % key, "hop %d, max-context %s, corpus %d tok" %
                 (a.hop, pinned_context or "per-rung", len(hay)),
                 "switches: " + " ".join(f"{k}={v}" for k, v in SHIPPED_SWITCHES.items())])
    (outdir / "cells.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"\nwrote {outdir}/cells.json, manifest.json, summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
