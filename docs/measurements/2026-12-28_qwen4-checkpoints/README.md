# Qwen4: checkpoints in memory and on disk, with resume

**Run on 2026-12-28 on TELETRAN-1** (RTX 5060 Ti 16 GB). Requests in `ckpt_test.py`, responses and server logs in
`runs/`.

## What changed

- A snapshot (`qwen4_gpu.rs` `Snap`) now holds the KV rows before its position as well as the recurrent state.
  The recurrent state is the delta-net states, the convolution histories and the PLE ring, 66 MB. The KV rows are
  the f16 or quantized K/V with the 8-bit ring rows and their tags, the raw indexer keys and the pooled QSA keys.
  When the engine still holds the snapshot's tokens, only the recurrent part is written back. Otherwise the rows go
  back too, so a checkpoint survives an unrelated request in between.
- Host memory keeps at most 8 snapshots and 6 GB. They are taken at the end of every prompt, at the start of its
  last message and after every `cache_control` message.
- Disk cache (`--kv-cache-dir`, `--kv-cache-gb`, `--kv-cache-min`, the same flags as Inkling): after the answer,
  the client's checkpoints are written as files `q4-<hash>-<tokens>.q4snap`. For prompts of at least
  `--kv-cache-min` tokens, the end and the last message are written too. Each file is signed with the model (name
  and bytes of the files), the adapter file, the LoRA state, the KV mode and the context. At start-up and at a LoRA
  switch the server reads the headers of the files with its signature, and a prompt that starts with a file's tokens
  resumes from the longest one. The oldest files leave when the folder passes its budget.

## Run

```
inkwell serve --model …/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --port 8091 --kv-cache-dir b6/kvcache --kv-cache-min 100
python ckpt_test.py 8091 run1.json first      # then stop the server, start it again, and:
python ckpt_test.py 8091 run2.json restart
```

The three requests are: (1) a 387-token document as a system prompt with `cache_control`, plus a question;
(2) an unrelated short request that overwrites the KV rows; (3) the same system prompt with another question.

| | first server (empty cache) | after a restart |
|---|---|---|
| 1 | 432 tokens, none reused, 1.69 s; 416 (checkpoint) and 432 saved, 76 MB each, 0.13 s | 416 restored from disk in 0.07 s, prompt 0.48 s |
| 2 | 33 tokens | 33 tokens |
| 3 | 416 of 435 reused from memory although request 2 overwrote the rows, 0.33 s | 416 reused, 0.30 s |

The three answers after the restart are the same text as the first server's (temperature 0), so the state
restored from memory or disk gives what reading the prompt again gives. KV mode `mix` (the server default).
`qwen4-gpu` checks unchanged (KLD 0.000079, 93/93); Inkling's `logprobs` byte for byte the baseline's.
