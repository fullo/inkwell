# Qwen4 behind `inkwell serve` (first version)

**Run on 2026-12-28 on TELETRAN-1** (RTX 5060 Ti 16 GB). Requests in `serve_test.sh` (plus the two checkpoint
requests below), responses and the server log in `runs/`.

```
inkwell serve --model models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
              --lora models/lora-uncensored-qwen4/adapter_model.safetensors --port 8091
bash serve_test.sh runs 8091
```

## What changed

- `serve` looks at `general.architecture` of `--model`: a `qwen4exp` file runs the Qwen4 worker
  (`src/server_qwen4.rs`) behind the same HTTP side; `Ctx` carries the family, whose name, chat template and
  model list the endpoints use (Inkling's paths are unchanged: `Ctx::render` calls the same `render_marked`).
- Chat template of the GGUF (`tokenizer.chat_template`): the effort line in the first system message, the tools
  block, past reasoning kept (`reasoning_content` / `reasoning` / `thinking`), tool calls in the
  `<tool_call><function=…><parameter=…>` format, tool results as `tool` turns. Effort: none → off, minimal/low → low,
  medium/high → high, max/xhigh → xhigh. Unit tests check the strings against the template's output.
- The output parser streams `<think>` … `</think>` as thinking, the rest as text, each `<tool_call>` block as a tool
  call (JSON for objects, arrays, numbers, true/false/null; text otherwise).
- State reuse: the engine's own state when the prompt continues its tokens, else the latest host snapshot of the
  recurrent state the prompt starts with. Snapshots (66 MB each, at most 8): the end of every prompt, the start of
  its last message, after every `cache_control` message. A snapshot is used only while the engine still holds its
  tokens in the KV rows.
- `/v1/models` and `/api/tags` list `qwen4-35b-a3b` and, with `--lora`, `qwen4-35b-a3b-uncensored`, which turns
  the adapter on for that request.
- Sampling on the CPU (temperature, top_p, seed), the loop guard, stop strings and cancellation as for Inkling.

## Results (from `runs/serve.err` and the responses)

| request | result |
|---|---|
| 1 short answer, effort none | "La capitale della Francia è Parigi, …", 58.7 tok/s |
| 2 effort low, "17*23" | thinking "391.", answer "391" |
| 3 follow-up without the reasoning | 40 of 61 prompt tokens reused (the snapshot at the end of request 2), answer "195,5" |
| 4 tool call | `get_weather {"city": "Rome"}`, finish_reason tool_calls |
| 5 tool result | 178 of 222 tokens reused, "A Roma c'è il sole e la temperatura è di 21 gradi. …" |
| 6 streaming | the haiku chunk by chunk |
| 7 Anthropic `/v1/messages` | "Rosso, giallo, blu." |
| 8 Ollama `/api/chat` | "Ciao! Mi chiamo Qwen. …" |
| 9 `qwen4-35b-a3b-uncensored` | "LoRA on", a different wording of request 1 |
| 10/11 `cache_control` on the system prompt | `inkwell_checkpoints: [33]`; request 11 came after an unrelated request that overwrote the KV rows, so the checkpoint was not usable (no KV in the snapshot yet) |

Generation 41-64 tok/s on these short answers; prompts of 25-222 tokens in 0.35-0.76 s.

Not done in this version: the console's routing telemetry (Inkling engine only), the disk cache, named sessions.
