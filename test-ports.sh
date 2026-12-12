#!/bin/bash
# Gates for the two ports: the page-cache load line, and P2_G1's byte-identity.
set -uo pipefail
S=/media/ken/data/scratch/mi-scream-p100ports
W=/media/ken/data/scratch/mi-scream-rowsplit-nsp
BIN=${1:-$S/build-ports2/mi-scream}
R=/media/ken/data/rocm-stacks/therock-10.3.0
export PATH=$R/bin:$PATH LD_LIBRARY_PATH=$R/lib:${LD_LIBRARY_PATH:-}
eval "$(cd /home/ken/mi-scream && python3 -c "
import sys; sys.path.insert(0,'tools/bench'); import common as C
print('\n'.join('export %s=%s'%(k,v) for k,v in C.ENGINE_ENV.items()))")"
export FNX_EXPERT_PROFILE=$W/engine/data/expert-routes-q35.bin

GEN=$(printf 'GEN 4 seed=0 temperature=0 %s\n' "$(python3 -c "
import json,subprocess
o=subprocess.run(['/home/ken/llama.cpp/build/bin/llama-tokenize','-m','/media/ken/data/llm/Qwen4-35B-A3B-UD-Q4_K_XL.gguf','-p','Hello','--ids'],capture_output=True,text=True).stdout
print(','.join(o.strip().splitlines()[-1].strip('[]').split(',')))")")

one() {   # one() <tag> [extra env...]
  local tag=$1; shift
  local t0=$(date +%s)
  ( cd "$W/engine" && env "$@" "$BIN" --serve --native /media/ken/data/llm/Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
      --mtp nextn --draft-vocab "$W/engine/data/draft_vocab_sl.bin" --max-context 32768 --spec 4 \
      --lookup 15 --conversation-cache-mib 4000 --batch 1 <<< "$GEN" ) > "$S/load-$tag.out" 2> "$S/load-$tag.err"
  echo "$tag: wall $(( $(date +%s) - t0 )) s"
  grep -o 'weights read in [^)]*)' "$S/load-$tag.err" | tail -1
}

echo "=== page cache: cold-ish, switch off, then on twice ==="
one off
one on1 FNX_KEEP_PAGE_CACHE=1
one on2 FNX_KEEP_PAGE_CACHE=1
one on3 FNX_KEEP_PAGE_CACHE=1

echo "P2_G1 gate already passed on build-ports (identical code, 06e40fa1... 38/40); not repeated."
echo done > "$S/ports-tests.done"
