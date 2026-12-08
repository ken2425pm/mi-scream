#!/bin/bash
# run.sh DATA [--port 8080] [--host 127.0.0.1] [--config FILE] [--server DIR]: starts the OpenAI-compatible server
# (Strata's serve/server.py) with a run config: DATA/profile.json, which setup.sh wrote, or a config of your own such as
# hip-gfx900/profile-mi25-example.json for the gfx900 engine (gfx906/MI-50 planned). The engine loads in about 5
# minutes; then GET /health says "loaded": true and the API is at http://HOST:PORT/v1. Stop it with Ctrl+C, then check
# with rocm-smi (AMD) or nvidia-smi (P100) that the cards are free.
#
# The server is vendored (third_party/strata, Strata v0.2.9): it is the OpenAI-compatible front end, not the engine.
# The engine is mi-scream (build-gfx900/mi-scream, or build/split/mi-scream-2 on the P100 path); the config's "exe"
# names it. --server DIR takes another Strata checkout instead.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
say() { echo "run.sh: $*"; }
die() { echo "run.sh: $*" >&2; exit 1; }
USAGE="usage: bash run.sh DATA [--port 8080] [--host 127.0.0.1] [--config FILE] [--server DIR]"

[ $# -ge 1 ] && [ "${1#-}" = "$1" ] || die "$USAGE"
DATA=$1
shift
PORT=8080 HOST=127.0.0.1 CFG='' STRATA=''
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT=${2:?--port N}; shift 2 ;;
    --host) HOST=${2:?--host ADDRESS}; shift 2 ;;
    --config) CFG=${2:?--config FILE}; shift 2 ;;
    --server|--strata) STRATA=${2:?$1 DIR}; shift 2 ;;   # --strata: the old name, still accepted
    *) die "unknown option $1 ($USAGE)" ;;
  esac
done
abspath() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
DATA=$(abspath "$DATA")
CFG=$(abspath "${CFG:-$DATA/profile.json}")
STRATA=$(abspath "${STRATA:-$HERE/third_party/strata}")
PY=$STRATA/.venv/bin/python
[ -f "$CFG" ] || die "no $CFG: run setup.sh first, or pass --config (hip-gfx900/profile-mi25-example.json for gfx900)"
[ -x "$PY" ] && [ -f "$STRATA/serve/server.py" ] || die "no Strata server with its .venv in $STRATA: run setup.sh first, or pass --server DIR"

# what would stop the load, said before the 5 minutes rather than after
EXE=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["exe"])' "$CFG")
[ -x "$EXE" ] || die "the engine $EXE (\"exe\" in $CFG) is missing"
missing=$(ldd "$EXE" | grep "not found" || true)
[ -z "$missing" ] || die "the engine cannot find: $missing; set LD_LIBRARY_PATH to the toolkit's libraries (ROCm's for AMD, CUDA 12's for the P100)"
avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null || true)
kind=$("$PY" -c 'import json, sys; c = json.load(open(sys.argv[1])); m = c.get("model_name", ""); print("qwen4" if c.get("family") == "qwen4" else "q4" if "q4_k_xl" in m else "edge0" if "edge0" in m else c["env"].get("FNX_PLE_RAM", "1"))' "$CFG")
# what the engine holds once loaded: Qwen4-35B-A3B, UD-Q4_K_XL, Edge0, the 64 GB mode (fill_profile.py --ram 64) or the default
case $kind in qwen4) holds=40 ;; q4) holds=70 ;; edge0) holds=80 ;; 0) holds=46 ;; *) holds=85 ;; esac
if [ -n "$avail" ] && [ "$avail" -lt $((holds - 5)) ]; then
  say "WARNING: $avail GiB of RAM available; the engine holds about $holds GiB once loaded"
fi
# the cards the config names, and whether something already uses them (a warning, not a stop)
cards=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["gpu"])' "$CFG")
if command -v nvidia-smi >/dev/null; then
  used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$cards" || true)
  busy=$(echo "$used" | awk -F', ' '$2 > 1000 {print "card " $1 ": " $2 " MiB"}')
  [ -z "$busy" ] || say "WARNING: in use already: $busy"
else
  busy=''
  for i in $(echo "$cards" | tr ',' ' '); do
    f=/sys/class/drm/card$i/device/mem_info_vram_used   # amdgpu: VRAM in use, in bytes
    [ -r "$f" ] || continue
    used=$(cat "$f" 2>/dev/null || echo 0); used=${used:-0}
    [ "$used" -gt $((1 << 30)) ] || continue
    busy="$busy card $i: $((used / 1048576)) MiB;"
  done
  [ -z "$busy" ] || say "WARNING: in use already:$busy"
fi

say "Strata's server (OpenAI-compatible) on http://$HOST:$PORT with $CFG (the engine loads in about 5 minutes)"
cd "$STRATA"
exec "$PY" serve/server.py --engine strata --config "$CFG" --port "$PORT" --host "$HOST"
