#!/bin/bash
# download-models.sh [--model iq3_s|q4_k_xl|edge0|qwen4_35b] [--models DIR] [--no-pictures] [--check]
#
# Fetches the model files setup.sh expects, resumably and SHA-256 verified. This is the only script that
# downloads anything; setup.sh and run.sh never do.
#
#   bash download-models.sh --model qwen4_35b --models /data/models
#
# HF_TOKEN is sent to Hugging Face when set. Files already at the right size are skipped, partial ones resume.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
say() { echo "download-models.sh: $*"; }
die() { echo "download-models.sh: $*" >&2; exit 1; }
abspath() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }

MODEL=qwen4_35b MODELS='' PICTURES=1 CHECK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL=${2:?--model iq3_s, q4_k_xl, edge0 or qwen4_35b}
             case "$MODEL" in iq3_s|q4_k_xl|edge0|qwen4_35b) ;; *) die "--model: iq3_s, q4_k_xl, edge0 or qwen4_35b" ;; esac; shift 2 ;;
    --models) MODELS=${2:?--models DIR}; shift 2 ;;
    --no-pictures) PICTURES=0; shift ;;
    --check) CHECK=1; shift ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option $1" ;;
  esac
done
MODELS=$(abspath "${MODELS:-$HERE/models}")

ISTA=https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09   # Strata's pin
UNSLOTH=https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/084c631ac221016019d6e0a863afe92d90edd3b0/UD-Q4_K_XL
EDGE0=https://huggingface.co/Edge0/Edge0-145B-NVFP4/resolve/cf9b3679e7da201a658a694e1730607193f2b032
QWEN4=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL

IQ3_S=(Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf)
Q4_K_XL=(Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf
         Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf)
EDGE0_FILES=(edge0-145b/model-skeleton.gguf edge0-145b/experts.bin edge0-145b/latent_dense_q8.bin edge0-145b/labels.bin)
QWEN4_FILES=(Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf)
MMPROJ=mmproj-Qwen3.8-Flash-Next-BF16.gguf
QWEN4_MMPROJ=mmproj-F16.gguf

declare -A SIZE=([${IQ3_S[0]}]=54817524224 [${IQ3_S[1]}]=28800138432
                 [${Q4_K_XL[0]}]=10946618 [${Q4_K_XL[1]}]=49720539552 [${Q4_K_XL[2]}]=32803030176 [${Q4_K_XL[3]}]=28800138432
                 [${EDGE0_FILES[0]}]=5991569248 [${EDGE0_FILES[1]}]=47563800576 [${EDGE0_FILES[2]}]=3743416320 [${EDGE0_FILES[3]}]=98304
                 [${QWEN4_FILES[0]}]=24719106144 [${QWEN4_FILES[1]}]=11520258240
                 [$MMPROJ]=907543008 [$QWEN4_MMPROJ]=899283200)
declare -A SHA=([${IQ3_S[0]}]=4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3
                [${IQ3_S[1]}]=316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113
                [${Q4_K_XL[0]}]=acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858
                [${Q4_K_XL[1]}]=45792ae869072d8229384c51c7c73dd959e191505252b41dd71852d9746f5ce4
                [${Q4_K_XL[2]}]=8c76e79d444b16a663d9c8db54e585ed3b1da13eebd2619c37b0c355da803c82
                [${Q4_K_XL[3]}]=5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36
                [${EDGE0_FILES[0]}]=ab49fbe7590cdcda45d7a2bcae4be0bd42c6a70b951d594a00eb158d7df0b72f
                [${EDGE0_FILES[1]}]=a39b0c127983b85d07326c8bad49260d6b475293b46e4166428c91a765ee593a
                [${EDGE0_FILES[2]}]=fbb25caaa0dcf45ef62f1a4945dcf98a53a166934a3b461b166fbafa831d87ca
                [${EDGE0_FILES[3]}]=ce9b4a20b92c5c866e65d84a3884c104986522471cf11cc5f797a153affbcc06
                [${QWEN4_FILES[0]}]=c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8
                [${QWEN4_FILES[1]}]=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
                [$MMPROJ]=b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0
                [$QWEN4_MMPROJ]=3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6)
declare -A URL

case $MODEL in
  iq3_s) NEEDED=("${IQ3_S[@]}") ;;
  q4_k_xl) NEEDED=("${Q4_K_XL[@]}") ;;
  edge0) NEEDED=("${EDGE0_FILES[@]}" "${IQ3_S[1]}") ;;
  qwen4_35b) NEEDED=("${QWEN4_FILES[@]}") ;;
esac
for f in "${IQ3_S[@]}"; do URL[$f]=$ISTA/IQ3_S/$f; done
for f in "${Q4_K_XL[@]}"; do URL[$f]=$UNSLOTH/$f; done
for f in "${EDGE0_FILES[@]}"; do URL[$f]=$EDGE0/${f#edge0-145b/}; done
for f in "${QWEN4_FILES[@]}"; do URL[$f]=$QWEN4/$f; done
[ "$MODEL" = qwen4_35b ] && MMPROJ=$QWEN4_MMPROJ
[ "$PICTURES" = 1 ] && { NEEDED+=("$MMPROJ"); URL[$MMPROJ]=$([ "$MODEL" = qwen4_35b ] && echo "$QWEN4/${MMPROJ}" || echo "$ISTA/$MMPROJ"); }

say "model files for $MODEL in $MODELS"
auth=()
[ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
for f in "${NEEDED[@]}"; do
  p=$MODELS/$f
  if [ -f "$p" ] && [ "$(stat -L -c %s "$p")" = "${SIZE[$f]}" ]; then say "have $f"; continue; fi
  if [ "$CHECK" = 1 ]; then say "would fetch $f"; continue; fi
  mkdir -p "$(dirname "$p")"
  part=$p.part
  if [ "$(stat -L -c %s "$part" 2>/dev/null || echo 0)" != "${SIZE[$f]}" ]; then
    say "fetching $f"
    curl -L --fail --retry 5 --retry-delay 20 -C - ${auth[@]+"${auth[@]}"} -o "$part" "${URL[$f]}" || die "fetch of $f failed (run again to resume)"
  fi
  [ "$(stat -L -c %s "$part")" = "${SIZE[$f]}" ] || die "$part has $(stat -L -c %s "$part") bytes, not ${SIZE[$f]}"
  say "checking $f (SHA-256)"
  [ "$(sha256sum "$part" | cut -d' ' -f1)" = "${SHA[$f]}" ] || die "$part does not match its SHA-256; delete it and run again"
  mv "$part" "$p"
  say "have $f"
done
say "done"
