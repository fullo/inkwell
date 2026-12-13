# Runs on TELETRAN-1, 2026-12-13

Binary: origin/main cd4e0db, release build, inkwell.exe sha256 d42ff1e07c75e74d0a3f479ccf1da1410a3703421aa4e29dd890273974423ade.
Model: Inkling-2-Mini-UD-IQ3_XXS.gguf, mode fast, ctx 140000, port 8087. Corpus: bench-corpus/llama.cpp.

- Run 1 (01:07-01:30 UTC): stages sizes, switch, fail. Output: sizes.jsonl, switch.jsonl, run1.log,
  fail_run1_empty-answers.jsonl and fail_run1_logs/ (env_run1.json, calibrate_run1.log).
- Run 2 (01:30-01:35 UTC): stage fail only, after one script fix. Output: fail.jsonl, fail_*.log/.cmd, run2_fail.log,
  env.json, calibrate.log.

Script fix between the runs: with max_tokens 24 the model is still thinking, so the text is in
`reasoning_content` (src/server.rs) and `content` is empty. Run 1 compared two empty strings, so every
`same_answer_as_ref` was vacuous. The script now records `reasoning` too and compares (answer, reasoning).
Timings are not affected. sizes.jsonl and switch.jsonl have `answer` empty for the same reason, and in switch
the history turns were sent as "(no answer)".

Known script limit: the documents are counted with /v1/messages/count_tokens before a server is started,
so the `counted` field of the `docs` line is null; the real sizes are `prompt_tokens` of each request.
