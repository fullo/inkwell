# Qwen4 LoRA (OpenUncensored), CPU reference, cloud container

Adapter: [OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA)
(rank 2, alpha 2, 138 MB, layers 8-33: `linear_attn.out_proj`, `self_attn.o_proj`, `mlp.shared_expert.down_proj`,
`mlp.experts` down projections). sha256 prefix 06d3def6a8db4cb0. Model: Unsloth Qwen4-35B-A3B-UD-IQ4_XS.

## Layout checks (the adapter is the exact low-rank form of W' = W - 1.5 B Bᵀ W, so lora_A must equal Bᵀ W)

Correlation of lora_A with Bᵀ W computed from the GGUF weights (dequantized with gguf-py), layer 10:

| tensor | layout read by qwen4_lora.rs | other layout |
|---|---|---|
| `ssm_out` (`linear_attn.out_proj`) | 0.99998 (columns permuted grouped -> tiled) | 0.045 (not permuted) |
| `ffn_down_exps`, experts 0 / 5 / 200 | 0.9983 / 0.9974 / 0.9975 (expert-major lora_A) | 0.617 / 0.045 / -0.024 (rank-major) |

lora_B of the experts: one column per rank, the same for all 256 experts and equal to the shared expert's
(max difference 0.0), which is what lets the FFN delta be B (Σ w_e A_e h_e + g A_sh h_sh).

## Effect on the 387-token text (docs/measurements/2026-12-27_qwen4-oracle/prompt.txt), CPU reference

| | mean NLL | perplexity |
|---|---|---|
| without LoRA | 1.4026 | 4.0659 |
| with LoRA | 1.4131 | 4.1087 (+1.05%) |
| llama.cpp prefill, without LoRA (reference) | 1.3937 | 4.0298 |

Without vs with LoRA: KLD 0.0697, same top-1 token at 89.1% of the positions. For comparison, the Inkling LoRA
raised perplexity by 1.15-1.25% (docs/experiments/2026-12-20_lora-uncensored).

Command: `INKWELL_Q4_LORA=adapter_model.safetensors INKWELL_DUMP_LOGITS=lora.bin inkwell qwen4-ref <part 1> <ids> 0`
(`adapter_config.json` next to the file). Refusals with and without the adapter are measured on slipstream.
