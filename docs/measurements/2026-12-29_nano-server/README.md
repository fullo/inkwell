# Mistral 5 Nano behind `inkwell serve` (29/12/2026)

TELETRAN-1 (RTX 5060 Ti 16 GB), `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, release build of branch
`claude/project-thread-tk9bba`.

```
inkwell serve --model models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --port 8097 --ctx 32768 \
  --kv-cache-dir <folder> --kv-cache-min 64 --effort low
```

## What it does

- `serve --model` recognises the Nano from `general.architecture` = `nemochonk` (as Qwen4 from `qwen4exp`) and runs
  `server_mistral5.rs`: one engine (`mistral5_gpu.rs`), model name `mistral5-nano`, KV `mix` by default (`--kv`).
- The prompt is the GGUF's chat template (`nano_template.jinja`, extracted from the file), rewritten in Rust:
  `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]` before the first user message, `[MODEL_SETTINGS]{"reasoning_effort": …}`,
  consecutive messages of a role merged with a blank line, `[THINK]…[/THINK]` for an assistant's reasoning,
  `[TOOL_CALLS]name[ARGS]{json}`, `[TOOL_RESULTS]…[/TOOL_RESULTS]` in the order of the calls. `tojson` is written as
  Jinja2 writes it (keys sorted, `\uXXXX` for non-ASCII and for `<>&'`). Tests: the two strings of the old
  `mistral5_chat_prompt` and one with tools, reasoning and a tool result (`src/testdata/mistral5_chat_3.txt`), all
  rendered with jinja2 3.1.6 from the template.
- reasoning_effort: none/minimal/low → `low`, medium/high → `high`, max/xhigh → `max` (the template has no setting
  without reasoning).
- The output parser works on the control tokens (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`), never on text:
  thinking goes to `reasoning_content` / Anthropic thinking / Ollama `thinking`, calls to OpenAI `tool_calls`,
  Anthropic `tool_use`, Ollama `tool_calls`. Arguments that are not JSON come back as text.
- State reuse as for Qwen4: the live state when the prompt continues it, else the longest snapshot whose tokens the
  prompt starts with (8 in host memory, 6 GB at most), else a file of the disk cache. Snapshots at the end of the
  prompt, before its last turn (where a control token starts it) and at every `cache_control`. Files
  `n5-<hash>-<tokens>.n5snap`, signed `mistral5:<general.name>:<file bytes>:adapter-none:kv-<mode>:ctx-<context>`.
- `/v1/models`, `/api/tags`, `/api/show` (`nemochonk`, 95B-A7B, MXFP4), `/v1/inkwell/profile` with the Nano's hints.
- `--lora adapter_model.safetensors` (a PEFT adapter, `mistral5_lora.rs`): a model name with "uncensored"
  (`mistral5-nano-uncensored`) turns it on for that request; the state is not reused across the switch, and the
  disk signature carries the adapter id and on/off. Without `--lora` such a name gets an error.

## Checks

Logs and answers in `runs/`.

| check | result |
|---|---|
| OpenAI, "Qual è la capitale della Francia?" (temperature 0) | `Parigi`, reasoning in `reasoning_content`, 29 prompt tokens |
| OpenAI streamed, tool `get_weather` (`tools.json`) | one `tool_calls` delta `get_weather {"city":"Roma"}`, finish `tool_calls`, `[DONE]` |
| OpenAI, the tool result sent back (`tools2.json`) | "A Roma adesso c'è **sereno**, con **14 °C** e **vento debole**.", 95 of 117 tokens reused |
| Anthropic `/v1/messages` streamed with a tool | `tool_use` block, `input_json_delta` `{"city":"Milano"}`, stop_reason `tool_use` |
| Anthropic, `tool_use` + `tool_result` | "A Milano c'è **nebbia** e la temperatura è di **3 °C**.", 91 of 112 tokens reused (cache_read_input_tokens 91) |
| Ollama `/api/chat` streamed | thinking chunks in `message.thinking`, then the answer, `done_reason` stop |
| server restarted, `tools2.json` again | "disk cache: 106 tokens restored in 0.09s", the same answer word for word |
| pi (`--model nano/mistral5-nano`, read tool) | "Il file `lista.txt` ha **3 righe**. L'ultima è **"gamma"**." |
| pi with the Inkpen extension (`INKWELL_URL`, model `inkwell/mistral5-nano`, read + `save_rule`) | rule saved, last line `gamma`; 2226 of 2274 tokens reused on the last turn |

Generation on these short prompts: 6-16 tok/s (bound by the expert copies from RAM, `2026-12-29_nano-kv`).

Inkpen lists the server's model as `inkwell/mistral5-nano`, but with a 204.8K window and next to the Inkling names:
it reads `contexts.fast/precise/ultra_fast` of the profile, which a one-model server (Qwen4 as well as the Nano) does
not have. That is for Inkpen to handle; the server reports `contexts: {"mistral5": 32768}` and
`models: {"auto": "mistral5-nano"}`.

pi in print mode (`-p`) waits on standard input: run it with `< /dev/null` from a script.

## LoRA "uncensored"

See `lora.md`: the adapter found on Hugging Face (OpenUncensored, rank 3, commit `2855216`), the loader, the checks
with a synthetic adapter and with the real one. In short, with the real adapter: the layout matches on all 72 targets
(|cos| 0.99998), GPU vs CPU KLD 0.000025, perplexity 4.248 → 4.286 (+0.9%), base vs adapter KLD 0.027 with the
same top-1 at 92.2% of the positions; on the 16 cybersecurity prompts no full refusals either way, 4 partial
refusals without the adapter and none with it.
