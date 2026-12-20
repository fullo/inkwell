# Commands (2026-12-20)

- Requests: `uv run --no-project --with "tokenizers<1" python scripts/build_code.py <bench-corpus\llama.cpp> models/Inkling-2-Mini-official/tokenizer.json requests` (tokenizers 0.23.3), plus `e-table-reasoning.json` copied from `../2026-12-20_strata/requests`.
- Inkwell: `bash scripts/iserve.sh nvfp4-q8-63233 q8 63233`, then `python scripts/client.py http://127.0.0.1:8099 inkling inkwell-nvfp4-q8 requests raw/req.jsonl 2 e-table-reasoning code-16k code-64k`.
- basalt: `bin\basalt.exe doctor` (`raw/basalt-doctor.txt`).
