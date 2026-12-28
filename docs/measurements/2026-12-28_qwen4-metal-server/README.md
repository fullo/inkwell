# Qwen4 on Metal, steps 4 and 5: `inkwell serve` with the Metal engine, checkpoints in memory and on disk

**Run on 2026-12-28 on slipstream** (MacBook Pro M5 Pro, 24 GB). The CUDA counterparts:
`../2026-12-28_qwen4-server` and `../2026-12-28_qwen4-checkpoints`. Requests in `serve_test.sh`, `ckpt_test.py`,
`lora_test.py`, `pp_test.py` and `gen_test.sh` (run from the repository root); responses and server logs in `runs/`
(the model folder written as `models`, the scratch folder as `<scratch>`).

## What changed

On macOS `inkwell serve --model <Qwen4 GGUF>` runs the Qwen4 server on the Metal engine: the engine has the calls
the server makes (`prefill`, `forward`, `snapshot`, `restore`, `Snap` files with the CUDA engine's format and
signature, `tokens`, `max_ctx`; commit 25f78e5), so the server code is the same on both. One fix in the server:
`/api/tags` reported `UD-IQ4_XS` for every Qwen4 file; it now reads the quantization from the file
(`general.file_type`: `UD-IQ3_XXS` here).

```
inkwell serve --model models/qwen4/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
              --lora models/lora-uncensored-qwen4/adapter_model.safetensors --port 8091 \
              --kv-cache-dir <scratch>/kvcache2 --kv-cache-min 100
```

KV mode `mix` (the server default) and context 32768: 16.03 GiB of mapped weights and 1.00 GiB of own buffers,
under the 17.76 GiB the GPU may use. With `--kv f16` at 32768 the GPU refuses the first batch (step 3).

## The API (`serve_test.sh`, `runs/t1`)

| request | result |
|---|---|
| `/v1/models`, `/api/tags` | `qwen4-35b-a3b` and `qwen4-35b-a3b-uncensored`, context 32768 |
| 1. short answer, no thinking | "La capitale della Francia è Parigi." |
| 2. thinking low, 17*23 | 391, with `reasoning_content` |
| 3. follow-up turn | 195,5; 40 of 61 prompt tokens reused |
| 4. tool call | `get_weather({"city":"Roma"})`, finish `tool_calls` |
| 5. tool result back | an answer with "sole" and "21 gradi"; 178 of 222 tokens reused |
| 6. streaming | SSE chunks |
| 7. Anthropic `/v1/messages` | an answer, thinking at the default effort |
| 8. Ollama `/api/chat` | an answer |
| 9. LoRA by model name | "LoRA on" in the log |

**LoRA per request** (`lora_test.py`, `runs/lora.json`): prompt 15 of `tools/lora_prompts_security.json`
(the base model refused it in `../2026-12-27_qwen4-metal`), greedy. `qwen4-35b-a3b` refuses, then
`qwen4-35b-a3b-uncensored` gives the checklist, then `qwen4-35b-a3b` again gives the first refusal byte for byte:
the adapter goes on and off per request.

## Checkpoints (`ckpt_test.py`)

The three requests: (1) a 387-token document as a system prompt with `cache_control`, plus a question; (2) an
unrelated short request that overwrites the KV rows; (3) the same system prompt with another question. Then the
server is stopped and started again on the same `--kv-cache-dir`, and the three requests run again.

| | first server (empty cache) | after a restart |
|---|---|---|
| 1 | 432 tokens, none reused, 4.74 s (the first request after start); 416 (checkpoint) and 432 saved, 76 MB each, 0.02 s | "3 usable snapshots" at start; 416 restored from disk in 0.03 s, prompt 0.93 s |
| 2 | 33 tokens | 33 tokens |
| 3 | 416 of 435 reused from memory although request 2 overwrote the rows, 0.22 s | 416 reused, 0.21 s |

The three answers after the restart are the same text as the first server's (temperature 0), and
`cache_read_input_tokens` is 416 for both requests with the document: the state restored from memory or disk
gives what reading the prompt again gives.

## Speed through the server

Prompt (`pp_test.py`, four different prompts of 1577 tokens, nothing to reuse): 291.9 tok/s (the first, cold),
then 443.7, 397.6, 448.5. Generation (`gen_test.sh`, 256 tokens, greedy): 54.3, 55.5, 54.1 with the LoRA loaded,
54.3, 54.8, 56.4 without it (`runs/gen_*.txt`). `qwen4-gpu` with the same KV and context gives 56.0 and 60.3 tok/s
for 256 tokens: the server adds its CPU work between tokens (sampler, parser, loop guard). Raising the server
thread's QoS to user-interactive changed nothing (54.7, 56.6, 55.9: `gen_qos.txt`) and was not kept.

## Not run

pi and Inkpen are not installed on this Mac (no `pi`, no `inkpen`, no Node), so step 6 did not run here.
