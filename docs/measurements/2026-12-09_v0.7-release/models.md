# Model files of the 0.7 measurements

SHA-256 computed on the files that were measured, then compared with the hashes Hugging Face publishes for the revision.

| file | bytes | SHA-256 | source and revision |
|---|---|---|---|
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` (fast, current; measurements in `suite/`) | 11,663,310,784 | `fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657` | unsloth/Inkling-2-Mini-GGUF at `8078d149286eec7193795413b9e0643da6d11fa1` |
| same name, earlier file (step 3 of `results.md` and everything before it) | 11,663,309,504 | `bd7ef0865adf119b5183e45e741c629bafa649769b33b5ebf689bb4bcc4690d6` | unsloth/Inkling-2-Mini-GGUF at `13bbdd720e18cf4e6be1d955f4db7b80446dde12` |
| `Inkling-2-Mini-UD-IQ2_XXS.gguf` (ultra fast) | 8,486,237,632 | `2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544` | unsloth/Inkling-2-Mini-GGUF: the hash matches `8078d149286eec7193795413b9e0643da6d11fa1`; the revision it was downloaded from was not recorded |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` (template of the conversion) | 17,629,760,736 | `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3` | unsloth/Inkling-2-Mini-GGUF at `8078d149286eec7193795413b9e0643da6d11fa1` |
| `Inkling-2-Mini-UD-Q8_K_XL.gguf` (quality reference) | 22,867,452,896 | `2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68` | unsloth/Inkling-2-Mini-GGUF at `8078d149286eec7193795413b9e0643da6d11fa1` |
| `model-00001-of-00001.safetensors` (official weights) | 19,526,019,168 | `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` | thinkingmachines/Inkling-2-Mini: weights, README and config match `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`; the download kept no revision record |
| `Inkling-2-Mini-official-NVFP4.gguf` (precise) | 15,591,333,568 | `aab292a22e996872266f601cd5ce4026b02618dade24f8a37174353be8b9be6d` | built here from the two files above, see below |

**The IQ3 file changed on Hugging Face** on 2026-11-23 (revision `19bf97a`). The new file has the layout of mainline
llama.cpp (architecture `inkling2_loop` instead of `inkling2`), and the weights are the same: the 588 tensors with the same
name are identical, 144 have a new name and the same values, and the 48 rows of the two `loop_*res_query` tensors are now
split among the 12 loop layers. Inkwell loads both. llama.cpp v1.1.1 loads only the new one, so use the current
file; the first command gets it, the second gets the earlier one if you want to repeat the older measurements.

```bash
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ3_XXS.gguf --revision 8078d149286eec7193795413b9e0643da6d11fa1 --local-dir models
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ3_XXS.gguf --revision 13bbdd720e18cf4e6be1d955f4db7b80446dde12 --local-dir models/earlier
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ2_XXS.gguf Inkling-2-Mini-UD-Q4_K_XL.gguf Inkling-2-Mini-UD-Q8_K_XL.gguf --revision 8078d149286eec7193795413b9e0643da6d11fa1 --local-dir models
hf download thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --local-dir models/Inkling-2-Mini-official
```

## The precise file
```bash
python tools/convert_official.py --official models/Inkling-2-Mini-official --template models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out models/Inkling-2-Mini-official-NVFP4.gguf --verify
```
This is the documented command (`docs/official-nvfp4.md`). The converter entered the repository in commit 6b342ba
(2026-12-02) and has not changed since; the file was built the day before (2026-12-01), so the exact version of the script
that wrote it was not recorded. The conversion was not repeated to check that it gives the same SHA-256: four layers are
requantized with torch, and another GPU or torch version may give a slightly different file.

## Other inputs
- **Corpus:** llama.cpp `v1.1.0`, commit `171527522610996f5f0acf12334e185156ca8f44`; `bench/bench.ps1 corpus` or
  `bench/bench.sh corpus` fetches and checks it.
- **llama-server of J and K** (and of the v0.6 measurements): the Unsloth build `1.1.0-dev`, 12858, commit `35002c6ef`.
  Binaries and source are public:
  [unslothai/llama.cpp, release b12858-mix-86f7dbf](https://github.com/unslothai/llama.cpp/releases/tag/b12858-mix-86f7dbf),
  file `app-b12858-mix-86f7dbf-windows-x64-cuda13-newer.zip`, SHA-256
  `3cf913ce669e895178faadcb0fe059bde4d76c4390a858c35116a582eaefdfc5`. It needs the CUDA 13 runtime on `PATH`; here it came
  from PyTorch. The commit is a merge made by Unsloth and is not in the history of ggml-org/llama.cpp.
- **llama-server of `llamacpp/`, Unsloth build**: `1.1.1-dev`, 13075, source commit `a572258166582ef316970f3145fe2b170059fea7`, from
  [unslothai/llama.cpp, release b13075-mix-55ce265](https://github.com/unslothai/llama.cpp/releases/tag/b13075-mix-55ce265), file
  `app-b13075-mix-55ce265-windows-x64-cuda13-newer.zip`, SHA-256 `58dbcd76e387ccb686321300b0fa5db1dc5a5167bee0b524777b5df1c0a93587`. It needs the
  CUDA 13 runtime DLLs on the PATH. There is another release with the same build number (`b13075-mix-e7321a7`): it is not this one.
- **llama-server of the measurements in `llamacpp/`:** official release
  [v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1), binaries of build
  [b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977), commit
  `1579b02545274244eb159d204218d8dfab37baf0`. Unpack both files in the same folder:
  `llama-b12977-bin-win-cuda-13.5-x64.zip` (SHA-256 `9498ee96fc0f1864422d0d9cc82edb0d5e604e3dc1b4dc80560d356a5d623a6e`) and
  `cudart-llama-bin-win-cuda-13.5-x64.zip` (SHA-256 `c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba`).
