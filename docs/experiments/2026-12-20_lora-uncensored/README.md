# LoRA that can be switched on and off: Inkling-2-Mini without refusals, for cybersecurity work

**Status: code ready, not measured yet.** Every number on this page that is not ours is the adapter authors' own,
with the source next to it.

## Why

Francesco works on cybersecurity and IT risk analysis: attack techniques explained for defenders, detection rules,
penetration test checklists, risk assessments. A model that refuses some of these requests ("I can't help with
that") gets in the way. He does not want a second model in place of the official one: he wants to switch the change
on when a task needs it, and off for everything else.

## What a LoRA is, in plain words

A weight matrix W turns a vector into another vector. A LoRA (low-rank adaptation) adds a small correction to it:
W becomes W + B A, where A and B are thin matrices. The OpenUncensored adapter has rank 2: A has 2 rows, B has 2
columns. Think of a large map (W) and a transparent sheet with two thin lines drawn on it (B A): laid over the map it
changes the route a little; taken away, the map is as it was.

The authors computed the "refusal direction" (the direction in the model's internal space that grows when it is
about to refuse) and wrote, for the attention output projection of layers 4-23, the correction that removes it.
Inside the loop (layers 6-17, three passes per token) the correction acts three times, as in the merged model.

## What Inkwell does

- `--lora FILE` loads `adapter_model.safetensors` (PEFT format; the scale `lora_alpha / r` comes from the
  `adapter_config.json` next to it). Only targets on the attention output projection (`attn.wo_ud`) are accepted.
- The weights in the GGUF do not change, whatever their quantization (NVFP4, IQ3, IQ2): after `W x` a small kernel
  adds `B (A x)`. For rank 2 that is two dot products over the input and two multiply-adds per output, for each of
  the 44 layer visits of a token that have an adapter.
- In `serve`, a request turns the adapter on with a model name that contains `uncensored`
  (`inkling-2-mini-uncensored`, `inkling-2-mini-fast-uncensored`, ...); any other name runs without it. The switch
  is a number in device memory read by the kernel: no new CUDA graph, no reload of the weights. The KV in VRAM was
  computed with the other state, so after a switch the prompt is read again; the disk cache keeps the two states apart
  (the adapter id is part of its signature).
- `chat`, `gen`, `ppl`, `logprobs` with `--lora` run with the adapter on.
- Not yet on Metal (the Mac build stops with a message).

## Sources (claims of the adapter authors, not measured by us)

- Method and numbers: [OpenUncensored blog post](https://huggingface.co/blog/OpenUncensored/inkling-2-mini-uncensored)
  and [the adapter](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored-LoRA): 20 BF16 tensors
  (`attn.wo_ud`, layers 4-23), experts untouched; MMLU 78.95% → 79.47% (1,140 questions); refusals on 32 harmful
  prompts 32 → 0. No KL divergence or perplexity, no agent or coding benchmarks.
- Their first attempt, which also edited the experts, lost 4-6 MMLU points (same post).

## Measurements to do (TELETRAN-1, RTX 5060 Ti)

1. Quality against the official weights, same file, same KV (q8), precise mode, 32K tokens of the benchmark corpus:
   `inkwell ppl --n 32768 --kv q8 --save base.bin`, then
   `inkwell ppl --n 32768 --kv q8 --lora models/lora-uncensored/adapter_model.safetensors --ref base.bin`
   (perplexity, top-1 agreement, KL).
2. Speed with the adapter on and off (generation and prompt reading), to check the cost of the extra kernel.
3. Refusals on 16 cybersecurity prompts (`tools/lora_prompts_security.json`), with and without the adapter:
   `python tools/lora_refusals.py`; the answers are read by hand, the keyword column only flags them.
