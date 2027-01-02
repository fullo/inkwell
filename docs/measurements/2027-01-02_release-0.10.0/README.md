# Release 0.10.0: the Windows package, the console and Inkpen

**Run on 2027-01-02 on TELETRAN-1** (RTX 5060 Ti 16 GB), one server at a time, desktop idle. Logs in `runs/`,
console client `bench3.py` (the same as in the 0.7.x checks).

## Package

`inkwell-v0.10.0-x86_64-pc-windows-msvc.zip` from the GitHub release v0.10.0 (workflow `release.yml`, run
53289468253): sha256 `6caae321…55cc3f`, the value in the release's `SHA256SUMS.txt`. `inkwell.exe` inside it:
sha256 `f0ff6d18…749400` (`runs/sha256.txt`). `inkwell --version` prints 0.10.0.

## Inkling: server and console

`inkwell serve --port 8085` from the repository folder (local `inkwell.json`: fast `Inkling-2-Mini-UD-IQ3_XXS.gguf`,
precise `Inkling-2-Mini-official-NVFP4.gguf`). The server started in precise mode (context 65536, 54.1 s) and moved
to fast mode (context 204800, 29.2 s) at the first request for `inkling-2-mini-fast` (`runs/inkling_server.err`).
`GET /console` answers 200.

`bench3.py`: a warm-up, then three requests of 1128 prompt tokens and three of 17976 (different texts, nothing
reused), 256 tokens at most, temperature 0, with the console closed, open in cumulative mode (polled every second)
and open token by token with the top 5 (`delay_ms` 0). Medians:

| console | prompt, 1128 tok | generation, 1128 | prompt, 17976 tok | generation, 17976 |
|---|---|---|---|---|
| closed | 1612.6 | 76.2 | 1837.0 | 72.9 tok/s |
| cumulative | 1603.9 | 75.3 (−1.2%) | 1838.7 | 72.2 (−0.9%) |
| token by token | 1609.6 | 72.9 (−4.4%) | 1839.4 | 69.8 (−4.2%) |

The telemetry answers: 48 layers visited, 48 routing rows, the last request traced. Token by token, all 256 tokens
carry the top 5 (`tokens_with_alts` 256); in cumulative mode none do, as expected. An open console in cumulative
mode costs 1% of generation speed. Token by token it costs 4%, as in the 0.7.3 check (76.2 → 72.5 tok/s on the
short prompt, `F:/Claude-Data/F--GitHub-Inference/v073check`).

## Inkpen 0.7.1 with Inkling

Inkpen tag v0.7.1 (`6bbaf8c`), a fresh clone: `npm ci`, `npm test` 58/58, `npm run typecheck` clean, and the six
end-to-end tests (`e2e`, `e2e:loop`, `e2e:unreadable`, `e2e:sandbox`, `e2e:stale`, `e2e:threshold`) all ok against
their mock server.

Live: pi 1.7.0 with its own agent folder (`PI_CODING_AGENT_DIR`, so the user's `~/.pi/agent` is untouched),
`-e <inkpen>`, `INKWELL_URL=http://127.0.0.1:8085`, `INKWELL_SESSION=off`. Inkpen registered the four models
`inkwell/inkling-2-mini` (262.1K), `-fast` (204.8K), `-precise` (65.5K) and `-ultra-fast` (262.1K). With
`--model inkwell/inkling-2-mini-fast`, "add `prodotto(a, b)` to calc.py, then run …" added the function and
reported `5 20`, which is correct (checked again with Python, `runs/pi_inkling.out`), in 8 s.

## Qwen4 UD-IQ4_XS from the server

`inkwell serve --port 8091 --model models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`: ready in 85.7 s,
context 32768, 13.63 GiB in VRAM and 5.94 GiB of experts in RAM (`runs/qwen4_server.err`). `/v1/models` lists one
model, `qwen4-35b-a3b` with `context_length` 32768; the profile reports `contexts: {"qwen4": 32768}`.

Inkpen 0.7.1 registers `inkwell/qwen4-35b-a3b` with a **32.8K** window, that is 32768, not 204.8K
(`runs/pi_q4_models.txt`). The same task as above, in English, with `--model inkwell/qwen4-35b-a3b`: function added,
`5 20` reported, 23 s. Four requests: 2278 prompt tokens read from scratch, then 2313/2336, 2429/2451 and 2503/2518
reused, generation 44-54 tok/s.

`GET /console` answers 200 and `/v1/inkwell/telemetry` answers, but with an empty model (no routing), as the README
says: the console's telemetry is for the Inkling engine only.

## Result

| | works |
|---|---|
| package sha256 | yes |
| Inkling server, fast and precise modes | yes |
| console: telemetry, routing, token-by-token top 5 | yes; cost 1% (cumulative), 4% (token by token) |
| Inkpen 0.7.1: unit, type check, e2e | yes |
| pi + Inkpen on Inkling, live | yes |
| Qwen4 from the server, pi + Inkpen, window 32768 | yes |
| console with Qwen4 | the page loads; no telemetry (documented limitation) |
