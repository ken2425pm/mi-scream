#!/bin/bash
# setup.sh DATA [options]: the P100 reference setup (upstream Scream-P100's model preparation): everything the engine
# needs besides itself, in the folder DATA (run build.sh first).
#
# On gfx900 (and, when it lands, gfx906/MI-50) the model files are the same, but the build is build.sh
# and the run config is hip-gfx900/profile-mi25-example.json (README-gfx900.md, docs/GUIDE.md). This script's own engine
# paths and card detection are the P100 ones; its model check and Strata-server steps are shared (the server
# ships vendored in third_party/strata, so nothing is cloned or downloaded here).
#
#   DATA/strata-v0.2.9   (replaced) the OpenAI-compatible server is vendored in the repo, third_party/strata/
#   DATA/models           the model's files (--model picks which); setup.sh only checks they are present, by size —
#                         run download-models.sh to fetch them, or --model-file to use one merged GGUF
#   DATA/prep/tokenizer   the tokenizer folder, from the GGUF's metadata (Strata's tools/strata_tokenizer.py)
#   DATA/prep/mtp-rt      the MTP draft layer: 5.2 GB read from Qwen's checkpoint and packed (Strata's tools/mtp_*.py); not for
#                         Qwen4-35B-A3B, whose draft layer is in its GGUF
#   third_party/strata/build-vision/bin/strata-vision   the picture encoder (not with --no-pictures)
#   DATA/profile.json     the run config (profile/fill_profile.py); an existing one is kept
#
# A step whose result is already there is skipped, so after an interruption it is simply run again.
#
#   bash setup.sh /data/flash-next
#   bash setup.sh /data/flash-next --check                    # the checks and what is still to do; changes nothing
#   bash setup.sh /data/flash-next --models /mnt/models --no-pictures --route-prior 0.15
#   bash setup.sh /data/flash-next --ram 64                   # a machine with 64 GB of RAM (README, "64 GB of RAM")
#   bash setup.sh /data/flash-next-q4 --model q4_k_xl         # Unsloth's UD-Q4_K_XL (README, "Unsloth's UD-Q4_K_XL")
#   bash setup.sh /data/edge0 --model edge0                   # Edge0's Edge0-145B-NVFP4 (README, "Edge0-145B")
#   bash setup.sh /data/qwen4-35b --model qwen4_35b           # Qwen4-35B-A3B, Unsloth's UD-Q4_K_XL (docs/QWEN4-35B.md)
#   bash setup.sh /data/qwen4-35b-q4e --models /data/qwen4-35b/models --model qwen4_35b --engine q4e   # the same on q4e: four chats at once (docs/Q4E.md)
#   bash setup.sh /data/flash-next-coder --models /data/flash-next/models --coder   # the Coder's experts only (README, "Coder")
#   bash setup.sh /data/flash-next-q4-fast --models /data/flash-next-q4/models --model q4_k_xl --fast   # the fast UD-Q4_K_XL, lossy
#   bash setup.sh /data/flash-next-q4-32 --models /data/flash-next-q4/models --model q4_k_xl --fast --ram 32   # the same with 32 GB of RAM
#   bash setup.sh /data/flash-next-q4-coder-32 --models /data/flash-next-q4/models --model q4_k_xl --coder --ram 32   # the Coder, 32 GB
#   bash setup.sh /data/flash-next-q4-64 --models /data/flash-next-q4/models --model q4_k_xl --ram 64   # the exact UD-Q4_K_XL, 64 GB
#
# Options:
#   --model M        iq3_s (default): ISTA-DASLab's GSQ-RCO IQ3_S; q4_k_xl: Unsloth's UD-Q4_K_XL (512k, needs 96 GB of RAM, or
#                    64 GB with --ram 64); edge0: Edge0's Edge0-145B-NVFP4 (512k, needs 96 GB of RAM); qwen4_35b: Qwen4-35B-A3B,
#                    Unsloth's UD-Q4_K_XL (768k, 64 GB of RAM; an engine of its own: run 'Q35=1 bash build.sh' first; of the
#                    options below that change the profile only --no-pictures; docs/QWEN4-35B.md)
#   --engine E       for --model qwen4_35b: split (default), mi-scream-2; q4e: our own engine for several conversations at once
#                    (run 'bash engine-q4e/build.sh' first; four at a time, no pictures; docs/Q4E.md). The other models: split only
#   --models DIR     the model files somewhere else; setup.sh only checks they are there (it never downloads)
#   --model-file F   one merged GGUF as the model (e.g. Qwen4-35B-A3B-UD-Q4_K_XL.gguf), instead of the shard names
#   --strata DIR     another Strata server tree (its serve/server.py and tools/) instead of the vendored
#                    third_party/strata; the server is the OpenAI-compatible front end, not the engine
#   --no-pictures    no projector, no encoder build, a profile without pictures
#   --pictures-gpu   the picture encoder on the first of the two cards only while pictures come (the engine's --vram-elastic;
#                    docs/GUIDE.md, "Pictures on a card"): a 4K picture in seconds instead of on the CPU, each card lends
#                    1.6 GiB of expert slots while the encoder runs. The default 96 GB mode only
#   --cpu-experts    FNX_CPU_EXPERTS=1 in the profile (--model q4_k_xl, the default 96 GB mode; docs/GUIDE.md, "Missing experts
#                    on the CPU"): a decode window's experts that are not in VRAM are computed on the CPU from their RAM
#                    copies while the cards compute the ones that are. For a machine with a card on a narrow or slow
#                    PCIe link (x8, x4) and CPUs with AVX2 and cores to spare (16 threads a card by default): tune/check.py
#                    says whether yours looks like one, tune/tune.py --allow-cpu-experts measures it. NOT BIT-EXACT: the CPU sums
#                    in fp32 where the cards sum in fp16, so the answers are not the same bits as without it, and two
#                    runs with it are not the same bits as each other. Without this option the profile is the exact one
#   --route-prior X  FNX_ROUTE_PRIOR in the profile: 0 (default) is exact; 0.15 is our production setting, faster, lossy
#   --ram 64         the 64 GB mode in the profile; default 96. IQ3_S: 262,144 positions, the lookup table from the disk.
#                    UD-Q4_K_XL (exact, not with --fast; docs/GUIDE.md, "UD-Q4_K_XL on 64 GB"): 524,288 positions, no expert
#                    pinned in RAM, the experts the cards do not hold in a RAM tier of 25 GiB a card and in the model's files
#                    (keep them on an SSD); the low-RAM engine: run 'bash build.sh --32g' first (the profile names build-32g/)
#   --ram 32         the 32 GB mode (--model q4_k_xl with --coder or --fast; docs/GUIDE.md, "32 GB of RAM"): no expert pinned in
#                    RAM, the Coder's experts the cards do not hold in a RAM tier filled from the model's files (FNX_SSD_EXPERTS);
#                    wants the files on an SSD. It has an engine of its own: run 'bash build.sh --32g' first (the profile names
#                    build-32g/). With --coder (and no --fast) it answers as the Coder profile does with 96 GB, bit for bit
#   --coder          route only to the 256 experts a layer that ISTA-DASLab's Coder release keeps (FNX_EXPERT_MASK): faster,
#                    lossy against the full model (it is a different model), for code; with either file
#   --fast           the fast UD-Q4_K_XL (--model q4_k_xl only; docs/GUIDE.md, "Fast UD-Q4_K_XL"): the Coder mask, FNX_ROUTE_PRIOR=1.0
#                    and FNX_ONEHOP=2, about 1.4x fresh writing and 2x code edits. LOSSY: answers are worded differently from
#                    the exact profile, instructions in other languages than English may be ignored; for code and English
#   --gpu A,B        the two P100 as nvidia-smi numbers them; default: the two there are, or with more the pair that hangs
#                    from two CPUs with the least VRAM in use (only when the profile is written; it is kept afterwards)
#   --check          only check and report
# Environment: HF_TOKEN (sent to Hugging Face if set), CUDA, HOSTCXX (as for build.sh), JOBS (encoder build, default 6).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
say() { echo "setup.sh: $*"; }
die() { echo "setup.sh: $*" >&2; exit 1; }

# the server ships vendored: third_party/strata (Strata v0.2.9, commit c62d5e3); see third_party/strata/README.md
# model files come from download-models.sh; setup.sh only checks for them and never downloads anything
IQ3_S=(Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf)
Q4_K_XL=(Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf
         Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf)
# Edge0: the skeleton GGUF (dense layers, router, tokenizer), the latent experts (NVFP4), D/U (Q8_0) and the experts' groups; its
# lookup table is the IQ3_S's second shard (the same table)
EDGE0_FILES=(edge0-145b/model-skeleton.gguf edge0-145b/experts.bin edge0-145b/latent_dense_q8.bin edge0-145b/labels.bin)
QWEN4_FILES=(Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf)
MMPROJ=mmproj-Qwen3.8-Flash-Next-BF16.gguf   # ISTA-DASLab's projector, also for UD-Q4_K_XL and Edge0 (ours runs it with all three)
QWEN4_MMPROJ=mmproj-F16.gguf   # Unsloth's projector, from Qwen4-35B-A3B's repository (the revision of QWEN4)
declare -A SIZE=([${IQ3_S[0]}]=54817524224 [${IQ3_S[1]}]=28800138432
                 [${Q4_K_XL[0]}]=10946618 [${Q4_K_XL[1]}]=49720539552 [${Q4_K_XL[2]}]=32803030176 [${Q4_K_XL[3]}]=28800138432
                 [${EDGE0_FILES[0]}]=5991569248 [${EDGE0_FILES[1]}]=47563800576 [${EDGE0_FILES[2]}]=3743416320 [${EDGE0_FILES[3]}]=98304
                 [${QWEN4_FILES[0]}]=24719106144 [${QWEN4_FILES[1]}]=11520258240
                 [$MMPROJ]=907543008 [$QWEN4_MMPROJ]=899283200)
declare -A SHA=()   # the downloader (download-models.sh) verifies the SHA-256; setup.sh checks the size only

[ $# -ge 1 ] && [ "${1#-}" = "$1" ] || die "usage: bash setup.sh DATA [--model iq3_s|q4_k_xl|edge0|qwen4_35b] [--engine split|q4e] [--models DIR] [--strata DIR] [--no-pictures] [--pictures-gpu] [--cpu-experts] [--route-prior X] [--ram 96|64|32] [--coder] [--fast] [--gpu A,B] [--model-file GGUF] [--check]"
DATA=$1
shift
MODEL=iq3_s ENGINE=split MODELS='' STRATA='' PICTURES=1 PICTURES_GPU=0 CPU_EXPERTS=0 PRIOR=0 RAM=96 RAM_SET=0 CODER=0 FAST=0 CHECK=0 GPU='' MODEL_FILE=''
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL=${2:?--model iq3_s, q4_k_xl, edge0 or qwen4_35b}
             case "$MODEL" in iq3_s|q4_k_xl|edge0|qwen4_35b) ;; *) die "--model: iq3_s, q4_k_xl, edge0 or qwen4_35b" ;; esac; shift 2 ;;
    --engine) ENGINE=${2:?--engine split or q4e}; case "$ENGINE" in split|q4e) ;; *) die "--engine: split or q4e" ;; esac; shift 2 ;;
    --models) MODELS=${2:?--models DIR}; shift 2 ;;
    --model-file) MODEL_FILE=${2:?--model-file GGUF}; shift 2 ;;
    --strata) STRATA=${2:?--strata DIR}; shift 2 ;;
    --no-pictures) PICTURES=0; shift ;;
    --pictures-gpu) PICTURES_GPU=1; shift ;;
    --cpu-experts) CPU_EXPERTS=1; shift ;;
    --route-prior) PRIOR=${2:?--route-prior X}; shift 2 ;;
    --ram) RAM=${2:?--ram 96, 64 or 32}; RAM_SET=1; [ "$RAM" = 96 ] || [ "$RAM" = 64 ] || [ "$RAM" = 32 ] || die "--ram: 96, 64 or 32"; shift 2 ;;
    --coder) CODER=1; shift ;;
    --fast) FAST=1; shift ;;
    --gpu) GPU=${2:?--gpu A,B}; echo "$GPU" | grep -Eq '^[0-9]+,[0-9]+$' && [ "${GPU%,*}" != "${GPU#*,}" ] ||
             die "--gpu: two different card numbers as nvidia-smi shows them, e.g. 1,2"; shift 2 ;;
    --check) CHECK=1; shift ;;
    *) die "unknown option $1" ;;
  esac
done
[ "$RAM" != 64 ] || [ "$MODEL" != edge0 ] || die "--ram 64: not with Edge0 (its profile needs 96 GB); the IQ3_S file or the UD-Q4_K_XL"
[ "$RAM" != 64 ] || [ "$FAST" = 0 ] || die "--ram 64: the exact UD-Q4_K_XL only; the fast profile below 96 GB is --ram 32 (it runs on 64 GB too)"
[ "$RAM" != 32 ] || { [ "$MODEL" = q4_k_xl ] && [ "$CODER$FAST" != 00 ]; } ||
  die "--ram 32: only with --model q4_k_xl and --coder or --fast (docs/GUIDE.md, \"32 GB of RAM\")"
[ "$CODER" = 0 ] || [ "$MODEL" != edge0 ] || die "--coder: not with --model edge0 (the Coder's list names Flash-Next's experts, not Edge0's)"
[ "$PICTURES_GPU" = 0 ] || [ "$PICTURES" = 1 ] || die "--pictures-gpu: not with --no-pictures"
[ "$CPU_EXPERTS" = 0 ] || { [ "$MODEL" = q4_k_xl ] && [ "$RAM" = 96 ]; } ||
  die "--cpu-experts: with --model q4_k_xl in the default 96 GB mode only (docs/GUIDE.md, \"Missing experts on the CPU\")"
[ "$PICTURES_GPU" = 0 ] || [ "$RAM" = 96 ] || die "--pictures-gpu: the default 96 GB mode only (docs/GUIDE.md, \"Pictures on a card\")"
[ "$FAST" = 0 ] || [ "$MODEL" = q4_k_xl ] || die "--fast: only with --model q4_k_xl (the settings were measured on UD-Q4_K_XL only)"
[ "$FAST" = 0 ] || [ "$PRIOR" = 0 ] || die "--fast sets FNX_ROUTE_PRIOR=1.0 itself: leave --route-prior out"
[ "$ENGINE" = split ] || [ "$MODEL" = qwen4_35b ] || die "--engine q4e: only with --model qwen4_35b"
[ "$ENGINE" = split ] || PICTURES=0   # q4e reads no pictures
if [ "$MODEL" = qwen4_35b ]; then   # one profile, measured as it is (docs/QWEN4-35B.md)
  [ "$RAM_SET$PICTURES_GPU$CPU_EXPERTS$CODER$FAST" = 00000 ] && [ "$PRIOR" = 0 ] ||
    die "--model qwen4_35b: one profile only (no --ram, --pictures-gpu, --cpu-experts, --coder, --fast, --route-prior)"
fi
abspath() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
DATA=$(abspath "$DATA")
MODELS=$(abspath "${MODELS:-$DATA/models}")
STRATA=$(abspath "${STRATA:-$HERE/third_party/strata}")   # vendored server: serve/, strata_control/, strata_cli/, tools/
PREP=$DATA/prep
EXE=$HERE/build-gfx900/mi-scream
BUILD_CMD="bash build.sh"
if [ "$MODEL" = qwen4_35b ] && [ "$ENGINE" = q4e ]; then   # q4e (P100/CUDA; not the gfx900 path)
  EXE=$HERE/engine-q4e/build/q4e; BUILD_CMD="bash engine-q4e/build.sh"
elif [ "$MODEL" = qwen4_35b ]; then   # Qwen4-35B-A3B's geometry is compiled in: its own build
  EXE=$HERE/build-gfx900-q35/mi-scream; BUILD_CMD="Q35=1 bash build.sh"
fi
GG=${GG:-$HERE/third_party/llama.cpp}   # the vendored ggml headers (the build needs nothing else)
GGUF_PY=${GGUF_PY:-$GG/gguf-py}         # llama.cpp's gguf-py, which Strata's tokenizer and MTP tools import

case $MODEL in
  iq3_s) NEEDED=("${IQ3_S[@]}") ;;
  q4_k_xl) NEEDED=("${Q4_K_XL[@]}") ;;
  edge0) NEEDED=("${EDGE0_FILES[@]}" "${IQ3_S[1]}") ;;   # the skeleton first: the tokenizer comes from it
  qwen4_35b) NEEDED=("${QWEN4_FILES[@]}") ;;
esac
NEXTN=0   # the draft layer inside the model's GGUF (Qwen4-35B-A3B's blk.40), not prepared from Qwen's checkpoint
[ "$MODEL" = qwen4_35b ] && NEXTN=1
SHARD1=${NEEDED[0]}
NATIVE=$MODELS/$SHARD1
if [ -n "$MODEL_FILE" ]; then   # a single merged GGUF: one file, nothing to fetch
  MODEL_FILE=$(abspath "$MODEL_FILE")
  [ -f "$MODEL_FILE" ] || die "no $MODEL_FILE (--model-file)"
  NEEDED=() ; NATIVE=$MODEL_FILE ; SHARD1=$(basename "$MODEL_FILE")
fi
[ "$MODEL" = qwen4_35b ] && MMPROJ=$QWEN4_MMPROJ
[ "$PICTURES" = 1 ] && NEEDED+=("$MMPROJ")
TODO=0
todo() { TODO=$((TODO + 1)); say "to do: $*"; }
ok() { say "ok: $*"; }
gb() { awk -v b="$1" 'BEGIN {printf "%.1f GB", b / 1e9}'; }

# ------------------------------------------------------------------ checks
[ -x "$EXE" ] || die "no $EXE: run '$BUILD_CMD' first"
if [ ! -d "$GGUF_PY/gguf" ]; then   # Strata's tokenizer and MTP tools import gguf-py; the engine build does not
  if [ "$CHECK" = 1 ]; then todo "llama.cpp's gguf-py at $GGUF_PY (Strata's tokenizer and MTP tools import it; set GGUF_PY)"
  else die "no $GGUF_PY/gguf: set GGUF_PY=<llama.cpp checkout>/gguf-py (the engine build itself needs only the vendored headers)"; fi
fi
command -v python3 >/dev/null || die "python3 is needed"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || die "Python 3.10 or newer is needed"
if grep -qs '^STRATA_SPLIT_PF_JOB:[A-Z]*=64$' "$HERE/build/CMakeCache.txt"; then
  say "note: this engine was built with prompt-path jobs of 64 rows; one built with the current 'bash build.sh' (96 rows) reads long prompts faster (README, \"Build\")"
fi

# P100 reference: the two P100 are found with nvidia-smi (the AMD path uses hip-gfx900/profile-mi25-example.json).
# --gpu, else with more than two the pair that hangs from two CPUs (each card its own link to memory) with the
# least VRAM in use; a user's 4-card machine wrote 45 tok/s on two cards behind one PCIe switch and 58 on one card per CPU
pick_pair() {   # lines "index used numa" -> "i,j"
  awk 'BEGIN {n = 0}
       {ix[n] = $1; used[n] = $2; node[n] = $3; n++}
       END {best = -1
            for (i = 0; i < n; i++) for (j = i + 1; j < n; j++) {
              s = (node[i] == node[j] || node[i] < 0 ? 1000000 : 0) + (used[i] > used[j] ? used[i] : used[j])
              if (best < 0 || s < best) {best = s; pair = ix[i] "," ix[j]}
            }
            print pair}'
}
GPU_LIST=0,1
if [ -n "$GPU" ]; then
  GPU_LIST=$GPU
  ok "two Tesla P100: cards $GPU_LIST (--gpu)"
elif command -v nvidia-smi >/dev/null; then
  p100=$( (nvidia-smi --query-gpu=index,name,pci.bus_id,memory.used --format=csv,noheader,nounits || true) | awk -F', ' '/P100/ {print $1, $3, $4}' |
    while read -r i bus used; do
      bdf=$(echo "$bus" | tr 'A-F' 'a-f'); bdf=${bdf: -12}
      echo "$i $used $(cat "${SYSFS:-/sys}/bus/pci/devices/$bdf/numa_node" 2>/dev/null || echo -1)"
    done)
  n=$(echo "$p100" | grep -c . || true)
  if [ "$n" = 2 ]; then
    GPU_LIST=$(echo "$p100" | awk '{print $1}' | paste -sd, -)
    ok "two Tesla P100: cards $GPU_LIST"
  elif [ "$n" -gt 2 ]; then
    GPU_LIST=$(echo "$p100" | pick_pair)
    ok "two Tesla P100: cards $GPU_LIST of $n ($(echo "$p100" | awk '{printf "%s%s: NUMA node %s, %s MiB in use", (NR > 1 ? "; " : ""), $1, $3, $2}'))"
    say "note: the engine runs on two cards; from two CPUs (or at least two PCIe switches) they copy faster; --gpu A,B picks them (docs/GUIDE.md, \"Other machines\")"
  else
    found=$(echo "$p100" | awk '{print $1}' | paste -sd, -)
    say "WARNING: nvidia-smi does not show two Tesla P100 (found: ${found:-none}); the profile names cards 0,1"
  fi
elif command -v rocm-smi >/dev/null 2>&1 || command -v amd-smi >/dev/null 2>&1; then
  ok "AMD cards: the profile names cards 0,1 (gfx900 / MI-25)"
else
  say "WARNING: no nvidia-smi or rocm-smi; the profile names cards 0,1"
fi
mem_gib=$(awk '/^MemTotal:/ {print int($2 / 1048576)}' /proc/meminfo)
if [ "$MODEL" = qwen4_35b ] && [ "$mem_gib" -lt 60 ]; then
  say "WARNING: $mem_gib GiB of RAM; Qwen4-35B-A3B's profile needs 64 GB (about 40 GiB once loaded)"
elif [ "$MODEL" = qwen4_35b ]; then
  ok "$mem_gib GiB of RAM"
elif [ "$RAM" = 96 ] && [ "$MODEL" = q4_k_xl ] && [ "$mem_gib" -lt 88 ]; then
  say "WARNING: $mem_gib GiB of RAM; this profile needs 96 GB; with 64 GB use --ram 64 (with --coder or --fast: --ram 32)"
elif [ "$RAM" = 96 ] && [ "$MODEL" != iq3_s ] && [ "$mem_gib" -lt 88 ]; then
  say "WARNING: $mem_gib GiB of RAM; this model needs 96 GB; with 64 GB use the IQ3_S file and --ram 64"
elif [ "$RAM" = 96 ] && [ "$mem_gib" -lt 88 ]; then
  say "WARNING: $mem_gib GiB of RAM; this profile needs 96 GB (about 85 GiB once loaded, more while loading); with 64 GB use --ram 64"
elif [ "$RAM" = 64 ] && [ "$mem_gib" -lt 60 ]; then
  say "WARNING: $mem_gib GiB of RAM; the 64 GB mode needs 64 GB"
elif [ "$RAM" = 32 ] && [ "$mem_gib" -lt 30 ]; then
  say "WARNING: $mem_gib GiB of RAM; the 32 GB mode needs 32 GB (and FNX_SSD_RAM_GIB lower than its 9.5 with less)"
else
  ok "$mem_gib GiB of RAM"
fi

# disk: what the missing model files and the MTP preparation still need
need=0
for f in "${NEEDED[@]}"; do
  have=$(stat -L -c %s "$MODELS/$f" 2>/dev/null || stat -L -c %s "$MODELS/$f.part" 2>/dev/null || echo 0)
  need=$((need + ${SIZE[$f]} - have))
done
if [ "$NEXTN" = 0 ]; then
  [ -f "$PREP/mtp-rt/experts.bin" ] || need=$((need + 7 * 1024 * 1024 * 1024))
  [ -f "$PREP/mtp-rt/experts-q4_0.bin" ] || need=$((need + 2 * 1024 * 1024 * 1024))
fi
avail_on() { local d=$1; while [ ! -d "$d" ]; do d=$(dirname "$d"); done; df -Pk "$d" | awk 'NR == 2 {print $4 * 1024}'; }
if [ "$need" -gt 0 ]; then
  for d in "$MODELS" "$PREP"; do
    free=$(avail_on "$d")
    [ "$free" -ge "$need" ] || say "WARNING: about $(gb "$need") still to write, $(gb "$free") free at $d"
  done
fi

# ------------------------------------------------------------------ Strata's server (vendored) and its Python environment
[ -f "$STRATA/serve/server.py" ] || die "no $STRATA/serve/server.py: pass --strata DIR (the server ships with the repo, in third_party/strata)"
if [ -f "$STRATA/.venv/.setup-ok" ]; then
  ok "Strata at $STRATA"
elif [ "$CHECK" = 1 ]; then
  todo "Strata's Python environment at $STRATA (python3 -m venv, pip -r requirements.txt)"
else
  say "Strata's Python environment"
  python3 -m venv "$STRATA/.venv"
  "$STRATA/.venv/bin/pip" install -q -r "$STRATA/requirements.txt"
  touch "$STRATA/.venv/.setup-ok"
fi
# Qwen4-35B-A3B's chat template and reasoning-effort words in Strata's server (engine-q35/serve_qwen4.py: behind the config's
# "family": "qwen4", so the same checkout still serves Flash-Next as before), and its pre-tokenizer in the picture encoder
if [ "$MODEL" = qwen4_35b ]; then
  if grep -qs EFFORT_QWEN4 "$STRATA/serve/frontend.py"; then
    ok "Strata's server knows Qwen4"
  elif [ "$CHECK" = 1 ]; then
    todo "teach Strata's server Qwen4's template (engine-q35/serve_qwen4.py)"
  else
    python3 "$HERE/engine-q35/serve_qwen4.py" "$STRATA"
  fi
fi

# ------------------------------------------------------------------ the model files (download-models.sh fetches them; here we only check)
MISSING=()
for f in "${NEEDED[@]}"; do
  p=$MODELS/$f
  if [ -f "$p" ] && [ "$(stat -L -c %s "$p")" = "${SIZE[$f]}" ]; then ok "$f"; continue; fi
  MISSING+=("$f")
  if [ "$CHECK" = 1 ]; then todo "model file $f ($(gb "${SIZE[$f]}")) in $MODELS"; fi
done
if [ "${#MISSING[@]}" -gt 0 ] && [ "$CHECK" = 0 ]; then
  die "missing in $MODELS: ${MISSING[*]}. Fetch them with: bash $HERE/download-models.sh --model $MODEL --models $MODELS"
fi

# ------------------------------------------------------------------ the tokenizer folder and the MTP draft layer
run_tool() { (cd "$STRATA" && STRATA_GGUF_PY="$GGUF_PY" .venv/bin/python "$@"); }
if [ -f "$PREP/tokenizer/vocab.json" ] && [ -f "$PREP/tokenizer/chat_template.jinja" ]; then
  ok "tokenizer at $PREP/tokenizer"
elif [ "$CHECK" = 1 ]; then
  todo "the tokenizer folder $PREP/tokenizer"
else
  say "the tokenizer folder"
  mkdir -p "$PREP"
  run_tool tools/strata_tokenizer.py --gguf "$NATIVE" --out "$PREP"
fi

if [ "$NEXTN" = 1 ]; then
  ok "MTP draft layer: in the model's GGUF"
elif [ -f "$PREP/mtp-rt/dense.bin" ] && [ -f "$PREP/mtp-rt/dense.txt" ] && [ -f "$PREP/mtp-rt/experts.bin" ]; then
  ok "MTP draft layer at $PREP/mtp-rt"
elif [ "$CHECK" = 1 ]; then
  todo "the MTP draft layer $PREP/mtp-rt (5.2 GB from Qwen's checkpoint)"
else
  say "the MTP draft layer: its tensors from Qwen's checkpoint (5.2 GB, resumable)"
  mkdir -p "$PREP/mtp-bf16"
  run_tool tools/mtp_fetch.py inventory --out "$PREP/mtp-bf16"
  run_tool tools/mtp_fetch.py fetch --out "$PREP/mtp-bf16"
  run_tool tools/mtp_fetch.py verify --out "$PREP/mtp-bf16"
  if [ ! -f "$PREP/mtp-q2_0.gguf" ]; then
    run_tool tools/mtp_pack.py --src "$PREP/mtp-bf16" --experts q2_0 --out "$PREP/mtp-q2_0.tmp.gguf"
    mv "$PREP/mtp-q2_0.tmp.gguf" "$PREP/mtp-q2_0.gguf"
  fi
  rm -rf "$PREP/mtp-rt.tmp"
  run_tool tools/mtp_rt.py --gguf "$PREP/mtp-q2_0.gguf" --out "$PREP/mtp-rt.tmp"
  mv "$PREP/mtp-rt.tmp" "$PREP/mtp-rt"
  say "the MTP draft layer is in $PREP/mtp-rt"
fi
# its experts as Q4_0 from the BF16 tensors (scripts/mtp_q4.py; the UD-Q4_K_XL profiles use them: writing +10 %, the same
# answers): the expert tensors are fetched again if mtp-bf16 is gone
if [ "$NEXTN" = 1 ]; then
  :
elif [ -f "$PREP/mtp-rt/experts-q4_0.bin" ]; then
  ok "Q4_0 draft experts at $PREP/mtp-rt/experts-q4_0.bin"
elif [ "$CHECK" = 1 ]; then
  todo "the Q4_0 draft experts $PREP/mtp-rt/experts-q4_0.bin (5 GB from Qwen's checkpoint unless $PREP/mtp-bf16 is there)"
else
  say "the MTP draft layer's experts as Q4_0"
  if [ ! -f "$PREP/mtp-bf16/tensors/mtp.layers.0.mlp.experts.down_proj.bin" ] || [ ! -f "$PREP/mtp-bf16/tensors/mtp.layers.0.mlp.experts.gate_up_proj.bin" ]; then
    mkdir -p "$PREP/mtp-bf16"
    run_tool tools/mtp_fetch.py inventory --out "$PREP/mtp-bf16"
    run_tool tools/mtp_fetch.py fetch --out "$PREP/mtp-bf16" --only mlp.experts
  fi
  (cd "$STRATA" && .venv/bin/python "$HERE/scripts/mtp_q4.py" "$PREP/mtp-bf16" "$PREP/mtp-rt/experts-q4_0.bin")
  say "$PREP/mtp-bf16 and $PREP/mtp-q2_0.gguf (6 GB) can be deleted now"
fi

# ------------------------------------------------------------------ the picture encoder (as ours: CUDA build, run on the CPU)
VISION=$STRATA/build-vision/bin/strata-vision
if [ "$PICTURES" = 0 ]; then
  ok "no pictures"
elif [ -x "$VISION" ] && ! [ "$STRATA/tools/vision/gguf_meta.h" -nt "$VISION" ]; then   # newer: patched since, build again
  ok "picture encoder at $VISION"
elif [ "$CHECK" = 1 ]; then
  todo "build the picture encoder $VISION"
else
  . "$HERE/scripts/toolchain.sh"
  pick_toolchain
  HOSTCC=$(dirname "$HOSTCXX")/$(basename "$HOSTCXX" | sed 's/g++/gcc/')
  [ -x "$HOSTCC" ] || HOSTCC=$(command -v gcc || true)
  [ -n "$HOSTCC" ] || die "no C compiler for the picture encoder (install gcc-13)"
  say "building the picture encoder (nvcc $CUDA_VER, $HOSTCXX)"
  cmake -S "$STRATA/tools/vision" -B "$STRATA/build-vision" -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$GG" \
    -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_CUDA_COMPILER="$NVCC" \
    -DCMAKE_CUDA_HOST_COMPILER="$HOSTCXX" -DCMAKE_C_COMPILER="$HOSTCC" -DCMAKE_CXX_COMPILER="$HOSTCXX"
  nice -n 10 cmake --build "$STRATA/build-vision" --target strata-vision -j "${JOBS:-6}"
  [ -x "$VISION" ] || die "the build gave no $VISION"
fi

# ------------------------------------------------------------------ the run config
CFG=$DATA/profile.json
if [ -f "$CFG" ]; then
  ok "run config $CFG (kept; delete it to write it again)"
  had=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("gpu", ""))' "$CFG" 2>/dev/null || true)
  [ -z "$GPU" ] || [ "$GPU" = "$had" ] || say "WARNING: the kept run config names cards $had, not $GPU (--gpu); set \"gpu\" in it or delete it"
elif [ "$CHECK" = 1 ]; then
  todo "the run config $CFG"
else
  mkdir -p "$DATA/logs"
  vis=()
  [ "$PICTURES" = 1 ] && vis=(--vision-exe "$VISION")
  [ "$PICTURES_GPU" = 1 ] && vis+=(--pictures-gpu)
  [ "$CPU_EXPERTS" = 1 ] && vis+=(--cpu-experts)
  coder=()
  [ "$CODER" = 1 ] && coder=(--coder)
  [ "$FAST" = 1 ] && coder+=(--fast)
  mtp=$PREP/mtp-rt
  [ "$NEXTN" = 1 ] && mtp=nextn
  python3 "$HERE/profile/fill_profile.py" --models "$MODELS" --mtp "$mtp" --tokenizer "$PREP/tokenizer" \
    ${vis[@]+"${vis[@]}"} ${coder[@]+"${coder[@]}"} --logs "$DATA/logs" --model "$MODEL" --route-prior "$PRIOR" --ram "$RAM" \
    --gpu "$GPU_LIST" --exe "$EXE" --engine "$ENGINE" --native "$NATIVE" --out "$CFG"
fi

if [ "$CHECK" = 1 ]; then
  say "$TODO step(s) to do"
else
  say "done. Start it with: bash $HERE/run.sh $DATA"
fi
