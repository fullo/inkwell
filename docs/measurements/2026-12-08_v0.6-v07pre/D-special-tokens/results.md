# Inkwell v0.7: preliminary measurements on the RTX 5060 Ti 16 GB, 2026-12-08

**Binary:** Inkwell v0.6.0, `F:\claude\v06doc\target\release\inkwell.exe`.
- md5 `50231bb042a0fbedf54ded0495cfea33`, the same as in the v0.6 measurements.
- Tag v0.6.0 = commit `f6434e10e0406f792929f3336e4bfe6f78a13b3a` (engine 20d3f0e).

**GPU:** RTX 5060 Ti, driver 621.47, 16,311 MiB.

**VRAM held by other programs before each run:** 1,594–1,865 MiB. That is **more than 1.5 GB** (desktop apps: Claude, WhatsApp, NVIDIA Overlay, Stream Deck, Armoury Crate and others). v0.6 had 1,254–1,264 MiB.

**Other engines:** before every run I checked that no other inkwell, inkling, llama-server or Ollama process was running. None was, and Ollama was not running.

**One heavy process at a time:** all runs were sequential.

**Models:**
- Precise mode: `F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf`.
- Fast mode: UD-IQ3_XXS. It is **not** in `models\` (that folder has only IQ2_XXS, Q4_K_XL and Q8_K_XL). I used `F:\Claude\Unsloth\hub\models--unsloth--Inkling-2-Mini-GGUF\snapshots\13bbdd72…\Inkling-2-Mini-UD-IQ3_XXS.gguf` (11,663,309,504 bytes). It is the same file that `inkwell.json` in the repository points to.

**Input files for C and E:** I extracted them from the v0.6.0 tag into `inputs\`.
- `src\loopguard.rs` does not exist on the current branch `perf/attention`.
- `src\kvdisk.rs` is identical to the copy in the working tree.
- md5: kvdisk.rs `42edbb38…`, loopguard.rs `76966283…`.

**Standby:** I kept the PC awake with a background PowerShell process that called `SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED)` (`scripts\keepawake.ps1`). No power setting was changed:
- The AC standby timeout was 900 s (0x384) before and is still 0x384 after (`powercfg_standby_before.txt`).
- At the end I removed the flag file. The process released the state and exited, and I checked that it no longer runs.

I did not change any code in the repository and made no commit, push, merge or tag. All raw files are in `F:\claude\v07pre\`: `env.json`, `scripts\`, and per run `*.cmd` (exact command, VRAM before, exit code), `*.out` and `*.err` (full stderr, UTF-8).

## D. Special tokens in UD-IQ3_XXS

- **Tool:** `inkwell inspect` does not print token_type. I read the file with gguf-py from the Unsloth Studio environment, read-only (`C:\Users\fullo\.unsloth\studio\unsloth_studio\Scripts\python.exe -I scripts\tokentypes.py <gguf>`).

**Result:**
- **Vocabulary:** 200,058 tokens.
- **token_type 1 (normal):** 199,998.
- **token_type 3 (control):** **60 tokens, ids 199998..200057**, one contiguous block.
- **token_type 4 (user defined):** **0**.
- **The 60 type-3 tokens:** 16 named tokens and 44 `<|unused_N|>`. The named ones:

| id | token | id | token |
|---|---|---|---|
| 199998 | `<\|unused\|>` | 200006 | `<\|content_model_end_sampling\|>` |
| 199999 | `<\|endoftext\|>` | 200008 | `<\|content_thinking\|>` |
| 200000 | `<\|message_user\|>` | 200010 | `<\|end_message\|>` |
| 200001 | `<\|message_model\|>` | 200022 | `<\|content_tool_error\|>` |
| 200002 | `<\|message_system\|>` | 200024 | `<\|content_xml\|>` |
| 200003 | `<\|message_tool\|>` | 200028 | `<\|begin_of_text\|>` |
| 200004 | `<\|content_text\|>` | 200049 | `<\|content_invoke_tool_json\|>` |
| 200005 | `<\|content_image\|>` | 200057 | `<\|content_invoke_tool_text\|>` |

The full list is in `D\special_tokens_list.txt`.

## Final state

- **Processes:** no inkwell, inkling, llama-server or Ollama process is running. VRAM is back to 1,752 MiB (desktop).
- **Standby:** the keep-awake process is closed and the power settings are unchanged (AC standby 900 s).
