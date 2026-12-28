#!/bin/bash
# bytes.sh <bin dir> <out dir>: the outputs that must not change: Inkling IQ3 logprobs (373 tokens + 32 generated,
# GPU), Qwen4 GPU vs CPU reference on 93 tokens (INKWELL_Q4_CHECK, GPU + qwen4-ref), Qwen4 GPU perplexity on 387
# tokens, the Qwen4 and Inkling tokenizers on the prompt
set -u
W=F:/Claude-Data/F--GitHub-Inference
export TMP=$W/nano/tmp TEMP=$W/nano/tmp TMPDIR=$W/nano/tmp
bin=$1/release/inkwell.exe; out=$2; mkdir -p $out
M=F:/GitHub/Inference/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
IDS387=$(tr -d '\r\n ' < F:/GitHub/Inference/.claude/worktrees/admiring-hertz-8c3bce/docs/measurements/2026-12-27_qwen4-oracle/prompt-ids.txt)
IDS93=$(echo "$IDS387" | cut -d, -f1-93)
cd F:/GitHub/Inference
"$bin" logprobs --model models/Inkling-2-Mini-UD-IQ3_XXS.gguf --tokens "$(tr -d '\r\n' < $W/qwen4b/ink_ids.txt)" --top 5 --gen 32 > $out/inkling.out 2> $out/inkling.err
INKWELL_Q4_CHECK=93 "$bin" qwen4-gpu $M "$IDS93" 8 > $out/kld.out 2> $out/kld.err
INKWELL_NLL_FROM=0 "$bin" qwen4-gpu $M "$IDS387" 1 > $out/ppl.out 2> $out/ppl.err
"$bin" qwen4-tok $M F:/GitHub/Inference/.claude/worktrees/admiring-hertz-8c3bce/docs/measurements/2026-12-27_qwen4-oracle/prompt.txt > $out/qwen4tok.out 2>&1
"$bin" tokenize --model models/Inkling-2-Mini-UD-IQ3_XXS.gguf "$(cat F:/GitHub/Inference/.claude/worktrees/admiring-hertz-8c3bce/docs/measurements/2026-12-27_qwen4-oracle/prompt.txt)" > $out/inktok.out 2>&1
echo finished
