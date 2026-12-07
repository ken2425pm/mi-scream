#!/usr/bin/env python3
"""build_subsets.py — freeze the regression subsets from the raw downloads.

  gsm8k_500.json : 500 GSM8K test items, question + the final number after '####'
  mmlu_500.json  : 500 MMLU test items, balanced across the 57 subjects (9 each, trimmed),
                   question + 4 choices + the answer index (0-3)

Run with any python that has pandas/pyarrow (e.g. `python3 tests/build_subsets.py`).

Environment (all optional; the defaults are repo-relative):
  BASE   repo root                    (default: the parent of this tests/ dir)
  TESTS  dir with the raw downloads and the frozen subsets (default: $BASE/tests)
"""
import json, os, re, collections
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("BASE") or os.path.dirname(HERE)
DATA = os.environ.get("TESTS") or HERE

# ---- GSM8K ----
rows = [json.loads(l) for l in open(os.path.join(DATA, "gsm8k_test.jsonl"))]
gsm = []
for r in rows[:500]:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", r["answer"])
    gsm.append({"q": r["question"], "answer": m.group(1).replace(",", "") if m else None})
json.dump(gsm, open(os.path.join(DATA, "gsm8k_500.json"), "w"), indent=1)
print("gsm8k_500: %d items, %d with an answer" % (len(gsm), sum(1 for g in gsm if g["answer"])))

# ---- MMLU ----
df = pd.read_parquet(os.path.join(DATA, "mmlu_test.parquet"))
print("mmlu parquet columns:", list(df.columns), "rows:", len(df))
by_subj = collections.defaultdict(list)
for i, row in df.iterrows():
    by_subj[str(row["subject"])].append(i)
print("subjects:", len(by_subj))

def ans_index(a):
    if isinstance(a, str):
        return "ABCD".index(a.strip().upper())
    return int(a)

per = 9
sel = []
for s in sorted(by_subj):
    sel.extend(by_subj[s][:per])
sel = sel[:500]
mmlu = []
for i in sel:
    row = df.iloc[i]
    mmlu.append({"q": str(row["question"]), "choices": [str(c) for c in row["choices"]],
                 "answer": ans_index(row["answer"]), "subject": str(row["subject"])})
json.dump(mmlu, open(os.path.join(DATA, "mmlu_500.json"), "w"), indent=1)
cnt = collections.Counter(m["subject"] for m in mmlu)
print("mmlu_500: %d items across %d subjects (min %d, max %d per subject)" %
      (len(mmlu), len(cnt), min(cnt.values()), max(cnt.values())))

print("\nsample GSM8K:", gsm[0]["q"][:70], "->", gsm[0]["answer"])
print("sample MMLU :", mmlu[0]["q"][:60], "| answer idx", mmlu[0]["answer"])
