# LoRA "uncensored" for Mistral 5 Nano (29/12/2026)

## On Hugging Face

The Hugging Face API, `base_model:adapter:mistralai/NemoChonk-Nano-95B-A7B-Preview`, on 29/12/2026: 27 repositories.
One of them is a PEFT adapter that makes the model uncensored:
**OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA**, commit `285521667b3f7a061e42ae0564ebd96aabf29896`
(28/12/2026). Files: `adapter_model.safetensors` (4,629,720 bytes, FP32), `adapter_config.json`, `merge_adapter.py`,
license "Mistral 5 Ecosystem Open-Weight License".

What the config and the model card say:

- PEFT LoRA, `r` 3, `lora_alpha` 3 (scale 1), no rsLoRA or DoRA, base revision `001e8a3`;
- 72 targets in blocks 8-35: `self_attn.o_proj` in every block (23 DeltaProduct, 5 attention),
  `mlp.routed_expert_up_proj` and `mlp.shared_experts.w2` in the 22 MoE blocks of that range;
- nothing was trained: the uncensored model removes a 3-dimensional subspace B from every tensor that writes into
  the residual streams, `W' = W - 1.15 B Bᵀ W`, and the adapter is that edit, `lora_B = -1.15 B`,
  `lora_A = Bᵀ W`;
- the layers are numbered by block, as in vLLM.

The other 26 are not an uncensored PEFT adapter for the base: PEFT adapters for other purposes (languages, reasoning,
a medical one), "abliterated" LoRAs in their own format with their own loader (`batschu/…-Abliterated-LoRA`), an
adapter for another engine (`WaveCut/…-OpenUncensored-LoRA-NInfer-all`, a GGUF for NInfer) and speculative-decoding
drafters. Whole uncensored models (`…-Uncensored`, `…-Abliterated`, `…-Heretic`) are listed as fine-tunes, not
adapters.

## What I wrote

- `mistral5_lora.rs`: reads the PEFT safetensors (`…layers.N.self_attn.o_proj`, `.mlp.routed_expert_up_proj`,
  `.mlp.shared_experts.w2`, `lora_A` / `lora_B`, F32/BF16/F16), checks every shape against the GGUF tensor of block N
  (`attn_output`, `ffn_latent_up`, `ffn_down_shexp`) and multiplies the scale into B.
- CPU reference (`mistral5.rs`) and CUDA engine (`mistral5_gpu.rs`, kernels `n5_lora` / `n5_lora_b`): `y += B (A x)`
  after each of the three projections, one token and in chunks. The switch is an int on the device, so the decode
  graphs stay as they are.
- `INKWELL_N5_LORA=adapter_model.safetensors` for `mistral5-ref`, `mistral5-gpu` and `mistral5-snapcheck`.
- `serve --model <nano gguf> --lora adapter_model.safetensors`: `mistral5-nano-uncensored` in `/v1/models` and
  `/api/tags`, the adapter on for the requests that ask for it.
- `inkwell mistral5-loracheck <gguf> <adapter>`: the layout check. For this kind of edit `lora_A = Bᵀ W` up to a
  factor, so with the right layout the rows of `lora_A` and of `lora_Bᵀ W_gguf` point the same way (|cosine| near
  1; a column permutation of the input, as llama.cpp's converter does for Qwen4's value heads, would show up as a
  cosine near 0).

The GGUF numbers its blocks as the adapter does: the blocks without an FFN are 11, 16, 21, 26, 31 and 35 and the
attention blocks in that range are 12, 17, 22, 27 and 32, which gives the adapter's 23 + 5 `o_proj` and 22 + 22 FFN
targets.

## Checked with a synthetic adapter

I did not download the adapter: the permission to download it is Francesco's, and I asked for it. To test the code
without it, `make_synthetic_lora.py` writes an adapter with the same names, shapes, rank and config, filled with
random values (4,630,984 bytes, against 4,629,720 of the real one: the same tensors).

| check | result |
|---|---|
| GPU vs CPU reference with the adapter, 64 tokens, chunks of 512 | mean KLD 0.000000, top 64/64, max \|dlogit\| 0.0018 |
| the same, token by token | mean KLD 0.000000, top 64/64 |
| the adapter changes the output (371 tokens, base vs synthetic) | KLD 0.084, top-1 89.2% |
| without the adapter | prompt logits `919cd4d0…`, as before |
| server, `mistral5-nano` → `-uncensored` → `mistral5-nano` | "LoRA on", "LoRA off"; the third answer and its reasoning are those of the first |
| `mistral5-loracheck` on random values | \|cos\| 0.0005-0.03, as expected for random A |

Logs: `runs/synlora-check-*.txt`, `runs/serve-lora-switch.log`.

## Left for the real adapter

Once `adapter_model.safetensors` and `adapter_config.json` are in `models/lora-uncensored-nano`:

1. sha256 of the file, `mistral5-loracheck` (the layout: |cos| near 1 on every target);
2. KLD GPU vs CPU with the adapter (`INKWELL_N5_LORA`, `INKWELL_N5_CHECK`);
3. perplexity with and without it on the oracle prompt;
4. refusals, base vs `-uncensored` through the server, on the prompts of the Qwen4 check
   (`2026-12-27_qwen4-lora`, branch `claude/qwen4-oracle`).
