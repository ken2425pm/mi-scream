#!/usr/bin/env python3
"""regression.py — capture + compare the regression sets.

  capture-oracle <set> <port> <out.json>   ask llama-server (raw /completion, temp 0 seed 0)
  gen-scream     <set> <out.gen>           write the GEN lines for the engine
  parse-scream   <set> <out.engine> <out.json>   decode the engine's T lines
  compare        <set> <key.json> <cand.json>    print the agreement and the mismatches

Sets: factual (100), gsm8k (500), mmlu (500).

Environment (all optional; the defaults are repo-relative, so a fresh clone runs):
  BASE            repo root                    (default: the parent of this tests/ dir)
  TESTS           data dir: gsm8k_500.json, mmlu_500.json (default: $BASE/tests)
  MODEL           the GGUF llama-tokenize uses (default: $BASE/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf)
  LLAMA_TOKENIZE  llama-tokenize binary        (default: llama-tokenize on PATH)
  VOCAB / MERGES  byte-level BPE files for parse-scream
                  (default: $BASE/models/tokenizer/vocab.json and .../merges.txt)
  SANITY_DIR      dir holding sanity100.py, for the `factual` set (default: $BASE/models)

Run parse-scream with a python that has `tokenizers` (PYTHON_TOK in the run_*.sh scripts).
"""
import json, os, re, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("BASE") or os.path.dirname(HERE)
DATA = os.environ.get("TESTS") or HERE
TOK = os.environ.get("LLAMA_TOKENIZE", "llama-tokenize")
MODEL = os.environ.get("MODEL") or os.path.join(BASE, "models", "Qwen4-35B-A3B-UD-Q4_K_XL.gguf")
VOCAB = os.environ.get("VOCAB") or os.path.join(BASE, "models", "tokenizer", "vocab.json")
MERGES = os.environ.get("MERGES") or os.path.join(BASE, "models", "tokenizer", "merges.txt")
SANITY_DIR = os.environ.get("SANITY_DIR") or os.path.join(BASE, "models")


def load_set(name):
    if name == "factual":
        sys.path.insert(0, SANITY_DIR)
        import sanity100
        return [{"q": q} for q in sanity100.QUESTIONS], 32
    if name == "gsm8k":
        return json.load(open(os.path.join(DATA, "gsm8k_500.json"))), 256
    if name == "mmlu":
        return json.load(open(os.path.join(DATA, "mmlu_500.json"))), 8
    raise SystemExit("unknown set: " + name)


def prompt(name, r):
    if name == "mmlu":
        c = r["choices"]
        return "Q: %s\nA. %s\nB. %s\nC. %s\nD. %s\nAnswer:" % (r["q"], c[0], c[1], c[2], c[3])
    return "Q: " + r["q"] + "\nA:"


def ask(port, p, n, stop=None):
    body = {"prompt": p, "n_predict": n, "temperature": 0, "seed": 0}
    if stop:
        body["stop"] = stop
    req = urllib.request.Request("http://127.0.0.1:%d/completion" % port, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900)).get("content", "")


def capture_oracle(name, port, out, limit=0):
    rows, n = load_set(name)
    stop = ["\n[Question]", "\nQ:"] if name == "gsm8k" else None
    if limit:
        rows = rows[:limit]
    res = []
    for i, r in enumerate(rows):
        res.append({"i": i, "a": ask(port, prompt(name, r), n, stop)})
        if i % 25 == 0:
            print("  oracle %s %d/%d" % (name, i, len(rows)), flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print("wrote %s: %d" % (out, len(res)))


def tok_ids(text):
    r = subprocess.run([TOK, "-m", MODEL, "-p", text], capture_output=True, timeout=300)
    out = r.stdout.decode("utf-8", errors="replace")
    ids = []
    for line in out.splitlines():
        s = line.strip()
        if " -> " in s and s.split(" -> ")[0].strip().isdigit():
            ids.append(int(s.split(" -> ")[0].strip()))
    return ids


def gen_scream(name, out, limit=0):
    rows, n = load_set(name)
    if limit:
        rows = rows[:limit]
    with open(out, "w") as f:
        for r in rows:
            ids = tok_ids(prompt(name, r))
            f.write("GEN %d seed=0 temperature=0 %s\n" % (n, ",".join(map(str, ids))))
    print("wrote %s: %d GEN lines" % (out, len(rows)))


def parse_tokens(path):
    out, cur = [], []
    for line in open(path):
        s = line.strip()
        if s.startswith("T "):
            try:
                cur.append(int(s.split()[1]))
            except ValueError:
                pass
        elif s.startswith("DONE"):
            out.append(cur)
            cur = []
    return out


def decode_ids(ids):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.decoders import ByteLevel
    vocab = json.load(open(VOCAB))
    merges = [tuple(l.split()) for l in open(MERGES) if l.strip() and not l.startswith('#')]
    tok = Tokenizer(BPE(vocab, merges))
    tok.decoder = ByteLevel()
    return tok.decode(ids)


def parse_scream(name, engine_out, out, limit=0):
    toks = parse_tokens(engine_out)
    if limit:
        toks = toks[:limit]
    res = [{"i": i, "a": decode_ids(ids)} for i, ids in enumerate(toks)]
    json.dump(res, open(out, "w"), indent=1)
    print("wrote %s: %d" % (out, len(res)))


def extract(name, text):
    if name == "gsm8k":
        m = re.search(r"[Tt]he answer is\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)", text)
        if m:
            return m.group(1).replace(",", "")
        m = re.search(r"####\s*([-+]?[\d,]+)", text)
        if m:
            return m.group(1).replace(",", "")
        nums = re.findall(r"[-+]?\d[\d,]*", text)
        return nums[-1].replace(",", "") if nums else None
    if name == "mmlu":
        m = re.search(r"\b([A-D])\b", text)
        return m.group(1) if m else None
    return re.split(r"\s+Q:", text, maxsplit=1)[0].split("\n")[0].strip()


def norm(s):
    if s is None:
        return None
    s = s.lower().strip()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[^a-z0-9. ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def agree(name, a, b):
    if name in ("gsm8k", "mmlu"):
        return extract(name, a) == extract(name, b)
    a, b = norm(extract(name, a)), norm(extract(name, b))
    if not a or not b:
        return a == b
    if a == b or a.startswith(b) or b.startswith(a):
        return True
    return len(a.split()) <= 3 and re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", b) is not None


def dataset_key(name, i):
    if name == "gsm8k":
        return json.load(open(os.path.join(DATA, "gsm8k_500.json")))[i]["answer"]
    if name == "mmlu":
        return chr(65 + json.load(open(os.path.join(DATA, "mmlu_500.json")))[i]["answer"])
    return None


def score(name, answersfile):
    ans = json.load(open(answersfile))
    ok = n = 0
    for r in ans:
        k = dataset_key(name, r["i"])
        if k is None:
            continue
        n += 1
        ok += (extract(name, r["a"]) == k)
    print("%s: %d/%d correct vs the dataset key (%.1f%%)" % (name, ok, n, 100.0 * ok / n if n else 0))


def compare(name, keyf, candf):
    key = {r["i"]: r for r in json.load(open(keyf))}
    cand = {r["i"]: r for r in json.load(open(candf))}
    same = miss = 0
    for i in sorted(key):
        if i not in cand:
            continue
        if agree(name, key[i]["a"], cand[i]["a"]):
            same += 1
        else:
            miss += 1
            print("MISS %3d key=%r cand=%r" % (i, extract(name, key[i]["a"]), extract(name, cand[i]["a"])))
    n = same + miss
    print("%s: %d/%d agree (%.1f%%)" % (name, same, n, 100.0 * same / n if n else 0))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "capture-oracle":
        capture_oracle(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 0)
    elif cmd == "gen-scream":
        gen_scream(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    elif cmd == "parse-scream":
        parse_scream(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 0)
    elif cmd == "compare":
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "score":
        score(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("capture-oracle|gen-scream|parse-scream|compare")
