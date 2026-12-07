"""PyTest gate for the regression captures.

Gate:    Scream's answer == the DATASET key, per question (GSM8K final number, MMLU letter).
         llama.cpp is NOT the key — it is only the reference engine, and its agreement with
         Scream is reported separately as the acceptability measurement (`regression.py compare`).

Run (after the captures exist), from the repo root:
  python -m pytest -q tests/test_regression.py

Environment (all optional; the defaults are repo-relative):
  BASE   repo root                    (default: the parent of this tests/ dir)
  TESTS  dir with the answers_*.json captures (default: $BASE/tests)
"""
import json, os
import pytest
from regression import load_set, extract, dataset_key, agree

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("BASE") or os.path.dirname(HERE)
DATA = os.environ.get("TESTS") or HERE
SETS = ("factual", "gsm8k", "mmlu")


def _load(name, side):
    p = os.path.join(DATA, "answers_%s_%s.json" % (name, side))
    return {r["i"]: r for r in json.load(open(p))} if os.path.exists(p) else None


KEY = {n: _load(n, "oracle") for n in SETS}   # llama.cpp, the reference engine
CAND = {n: _load(n, "scream") for n in SETS}  # Scream, the candidate


def _cases():
    cases = []
    for name in SETS:
        if CAND[name] is None:
            continue
        try:
            rows, _ = load_set(name)
        except Exception:
            continue
        for i in range(len(rows)):
            cases.append((name, i))
    return cases


CASES = _cases()


@pytest.mark.parametrize("name,i", CASES, ids=["%s-%03d" % c for c in CASES])
def test_accuracy(name, i):
    """The gate: the candidate's answer must equal the dataset key."""
    if name not in ("gsm8k", "mmlu"):
        pytest.skip("no dataset key for " + name)
    if CAND[name] is None or i not in CAND[name]:
        pytest.skip("index not captured")
    k = dataset_key(name, i)
    got = extract(name, CAND[name][i]["a"])
    assert got == k, "%s[%d] dataset key=%r candidate=%r" % (name, i, k, got)


@pytest.mark.parametrize("name,i", [c for c in CASES if c[0] == "factual"],
                         ids=["%s-%03d" % c for c in CASES if c[0] == "factual"])
def test_factual_agrees_with_reference(name, i):
    """The 100 factual prompts have no dataset key; score them as agreement with llama.cpp."""
    if KEY[name] is None or CAND[name] is None or i not in KEY[name] or i not in CAND[name]:
        pytest.skip("captures missing")
    assert agree(name, KEY[name][i]["a"], CAND[name][i]["a"]), \
        "factual[%d] key=%r cand=%r" % (i, extract(name, KEY[name][i]["a"]), extract(name, CAND[name][i]["a"]))
