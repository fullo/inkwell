# 9. Memory bandwidth and GPU-against-CPU checks — Inkwell v0.6.0, UD-IQ3_XXS

## Memory bandwidth (`INKWELL_KBENCH=1 inkwell profile <model> 0`, the `readbw` kernel)
Reads one expert weight tensor (layer 9 gate_up) 20 times per grid size:

| CTAs | GB/s |
|---|---|
| 144 | 423.1 |
| 288 | 425.8 |
| 576 | 425.7 |
| 1,152 | **428.7** |

So the card reads its memory at about **425 GB/s** (the README says ~420 GB/s: confirmed). CUDA-graph node
overhead: 0.45 µs per tiny kernel.

## GPU against the CPU reference
A 25-token prompt ("The quick brown fox jumps over the lazy dog. Once upon a time, in a small village by the sea,"),
then greedy tokens chosen by the CPU reference (`src/model.rs`, f32). KV f16 (the default of the development
commands). KL(CPU ‖ GPU) of the next-token distributions, per position.

| check | what the GPU does | positions | KL median | KL mean | KL max | same argmax |
|---|---|---|---|---|---|---|
| `gpu-check` | one token at a time (decode path, CUDA graph) | 41 | **0.0012** | 0.0048 | 0.064 | 39 / 41 |
| `pcheck` | the 25-token prompt in one batched prefill, then 16 decode steps | 17 | 0.0041 | 0.0071 | 0.041 | 16 / 17 |

- At the end of the batched prefill (pcheck step 0) KL is 0.014, against 0.0059 for the same position read one
  token at a time (gpu-check position 24).
- The two argmax differences are at near-ties: gpu-check position 22 (CPU top-1 p = 0.43) and 28 (p = 0.27); pcheck
  step 4 is the same position as gpu-check 28.

## Against the README before this measurement
- "~420 GB/s (measured)": confirmed, 423-429 GB/s.
- Validation: "KL divergence ~0.0015 per token in decoding, ~0.0001 in prefill". Decoding: confirmed (median
  0.0012). Prefill: **not confirmed** — on this prompt the batched prefill ends at KL 0.014, and its following decode
  steps have a median of 0.004. One prompt is a small sample; the "~0.0001" figure should be re-checked on more
  prompts or dropped.

## Commands
```bash
INKWELL_KBENCH=1 inkwell profile <UD-IQ3_XXS.gguf> 0          # kbench.txt
inkwell tokenize "<the sentence above>" --model <UD-IQ3_XXS.gguf>   # tokens.txt
inkwell gpu-check <UD-IQ3_XXS.gguf> <tokens> 16                # gpu-check.txt
inkwell pcheck <UD-IQ3_XXS.gguf> <tokens> 16                   # pcheck.txt
```

## Files
`env.json`, `kbench.txt` (every kernel's time and the bandwidth), `tokens.txt`, `gpu-check.txt`, `pcheck.txt`.
VRAM held by other programs: 1,289 MiB; no other engine.
