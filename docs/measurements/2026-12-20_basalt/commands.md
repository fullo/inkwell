# Commands (2026-12-20)

- Requests: `uv run --no-project --with "tokenizers<1" python scripts/build_code.py <bench-corpus\llama.cpp> models/Inkling-2-Mini-official/tokenizer.json requests` (tokenizers 0.23.3), plus `e-table-reasoning.json` copied from `../2026-12-20_strata/requests`.
- Inkwell: `bash scripts/iserve.sh nvfp4-q8-63233 q8 63233`, then `python scripts/client.py http://127.0.0.1:8099 inkling inkwell-nvfp4-q8 requests raw/req.jsonl 2 e-table-reasoning code-16k code-64k`.
- basalt: `bin\basalt.exe doctor` (`raw/basalt-doctor.txt`).
- basalt bench (2026-12-20, 23:2x local time, GPU free before the run: 759 MiB in use by the desktop, 0 %): from `basalt-v0.10.0-windows-x64`, `$env:CUDA_VISIBLE_DEVICES="0"; .\bin\basalt-bench.exe --community --submitter TELETRAN-1 --model F:\GitHub\Inference\basalt\models\Inkling-2-Mini-NVFP4-MX8.basalt --community-dir F:\GitHub\Inference\basalt\runs --logs F:\GitHub\Inference\basalt\runs\community-logs`. Console output in `raw/basalt/basalt-bench-community.txt`, the community JSON row in `raw/basalt/6384ee0b2c00.json`, the three engine logs in `raw/basalt/engine*.log`. Nothing was submitted upstream.
