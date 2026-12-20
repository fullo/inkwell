#!/usr/bin/env bash
# usage: sbench.sh LABEL MODEL_FILE PROMPT GEN [engine args...]   (env vars pass through)
E="/c/Users/fullo/AppData/Local/Strata/components/shapes/inkling2/engine/0.1.83-windows-x86_64-cuda-cuda13/strata-inkling.exe"
L=$1 M=$2 P=$3 G=$4; shift 4
export TMP='F:\Claude-Data\F--GitHub-Inference\strata-bench\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\strata-bench\tmp'
O=raw/bench-$L.log
echo "vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) env=$(env | grep ^STRATA_ | tr '\n' ' ') args=$*" > $O
timeout 1800 "$E" --bench --native "$M" --prompt-len $P --gen $G "$@" >> $O 2>&1
echo "$L: $(grep '^\[bench\]' $O | sed 's/.*| prefill/prefill/')  [$(grep -c 'VRAM pressure' $O) pressure lines] $(grep -o 'experts=[0-9]* VRAM / [0-9]* host' $O | head -1)"
