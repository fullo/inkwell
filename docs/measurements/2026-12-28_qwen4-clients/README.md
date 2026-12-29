# Qwen4: pi and Inkpen against `inkwell serve`, and the sampler

**Run on 2026-12-28 on TELETRAN-1** (RTX 5060 Ti 16 GB). The server is `inkwell serve` with Qwen4-35B-A3B
UD-IQ4_XS, KV mode `mix` and context 32768. Server logs and client output are in `runs/`.

## pi

pi ran with its own agent folder, holding only the provider in `pi-models.json`, and with `-p --no-session
--no-context-files --no-skills --no-extensions --thinking low`.

1. "Create a file fib.py … run it … print fib(30)". pi wrote `runs/fib.py`, ran it and answered 832040, which is
   correct. The run took three requests: 1438 prompt tokens read from scratch, then 1591 of 1624 and 1671 of 1688
   reused.
2. "Read fib.py and add a docstring example; then run python -c …". pi made four tool calls. It added doctest
   examples and reported the output, 55, which is correct. Every request reused all of the earlier prompt except
   its last message: 1388/1431, 1480/1586, 1721/1743 and 1786/1799 tokens.

## Inkpen

Inkpen was loaded with `-e F:/GitHub/inkpen`, `INKWELL_URL=http://127.0.0.1:8091` and `INKWELL_SESSION=off`. It
registered the model `inkwell/qwen4-35b-a3b` from `GET /v1/inkwell/profile`. To "How many lines does fib.py have?
Use a tool" it called a tool and answered 19, which is correct (`wc -l`). The second request reused 2306 of its 2322
tokens.

The profile now reports `kept_in_memory: 8` for Qwen4 (the host snapshots); before this it reported Inkling's
number.

## The sampler at temperature > 0

Before, the CPU sampler computed exp() over every token within e^-30 of the best one and sorted them all. Now it
keeps only the tokens within e^-16 (each of the others weighs less than 1e-7), and it sorts only when top_p < 1.
Greedy decoding (temperature 0) does not change. Run `temp_test.sh`: 300 tokens, the requests alternated, seed 7.

| | temp 0 | temp 1 |
|---|---|---|
| before | 53.4 (first request), 71.3 tok/s | 41.8, 46.9 tok/s |
| after | 66.4 (first request), 72.1 tok/s | 62.2, 71.1 tok/s |

## Prompt speed through the server

`pp_test.py` sends four different prompts of 1577 tokens, with nothing to reuse. The first runs at 300.7 tok/s
(cold). The other three run at 391.5, 392.4 and 388.3 tok/s, which matches `qwen4-gpu`'s prefill of 1024-2048
tokens in the prefill measurements.

Inkling's `logprobs` match the baseline's byte for byte.
