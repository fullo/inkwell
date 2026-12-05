#!/usr/bin/env bash
# Speeds for docs/inkwell-profile.example.json with Inkwell 0.6 (main), one process at a time.
O=/f/claude/v06/profile; cd "$O"
export TMP='F:\claude\perf\tmp' TEMP='F:\claude\perf\tmp' INKWELL_CORPUS='F:\GitHub\Inference-bench\bench\corpus\llama.cpp'
B=/f/claude/v06/inkwell-m1.exe
IQ3='F:\Claude\Unsloth\hub\blobs\64\642af3bb8bc95d634f3170b443be43db39e55efbc775bad4f3705b7b93aaa59e'
IQ2='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
run() { echo "$(date +%H:%M:%S) $1 $2 $3" >> run.log; "$B" matrix "$2" "$3" "$4" "$1" 2>> err.log | grep '^{' >> matrix.jsonl || echo "{\"label\":\"$1\",\"kv\":\"$3\",\"ctx\":$4,\"error\":true}" >> matrix.jsonl; }
run fast "$IQ3" mix 65536
for kv in q8 mix q4; do run fast "$IQ3" $kv 262144; done
for kv in mix q4; do for c in 32768 131072 262144; do run ultra_fast "$IQ2" $kv $c; done; done
for c in 32768 65536 131072; do run precise "$NV" mix $c; done
run fast_short "$IQ3" mix 1024
echo PROFILE-DONE >> run.log
