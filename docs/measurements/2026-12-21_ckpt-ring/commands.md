# Commands (2026-12-21)

All from Git Bash on TELETRAN-1, one heavy GPU process at a time (`guard` in `scripts/common.sh` stops a step if
another engine runs or other programs hold more than 2,600 MiB of VRAM; 759 MiB were in use by the desktop before
every step). Every `INKWELL_*` variable is unset before each run (`clean_env`).

- Builds: worktrees of `F:\Claude-Data\F--GitHub-Inference\inkwell-rel` at `6744407` (A, `F:\Claude\wt-a081`) and
  `618652e` (B, `F:\Claude\wt-ckpt`), `cargo build --release` with `CARGO_TARGET_DIR=F:\claude\b-a081` and
  `F:\claude\b-ckpt`. sha256 of both binaries in `env.json`.
- Step 1: `cargo test --release` in both worktrees (`raw/cargo-test.txt`); `bash scripts/check.sh` (gpu-check and
  pcheck, KV q8, fast and precise files, the 82-token prompt of 2026-12-13, 32 steps, the limits of docs/testing.md;
  pcheck also with `INKWELL_NO_SPLITK=1`). Output `raw/check/`.
- Step 2: `bash scripts/all.sh resume` → `python scripts/resume.py {A,B} {precise,fast} raw/resume/<v>_<m> resume`.
- Step 6: `bash scripts/all.sh speed ctxauto`: `inkwell matrix <model> <kv> 32768 <label>` (fast IQ3 mix, precise
  NVFP4 q8, one run each; `raw/speed/`) and `inkwell serve --ctx auto` / `--ctx-precise auto` (`raw/ctxauto/`).
- Steps 3, 5, 4: `bash scripts/all2.sh` → `resume.py ... port` (fast and precise), `resume.py ... bad` (fast; the
  other version's file is the fast file of step 2), and `scripts/sessions.py ... sizes` (copy of the 2026-12-13
  script, see its docstring) with `--ctx 140000`, fast IQ3, KV q8 and q4, three restarts.
- Tables: `python scripts/compare.py raw` (steps 2, 3, 5) and `python scripts/sizes_table.py raw` (step 4).

First tries kept for the record, not used in the tables:
- `raw/resume_first_try`: code-16k as one message. Nothing can resume from it (the engine keeps a checkpoint before
  the last message, here position 0; the end-of-prompt checkpoint cannot be used because the last token must be fed
  again), so every case had `cached_tokens` 0. Changed to two messages (the files, then the question).
- `raw/port_first_try`, `raw/bad_first_try`: the script stopped the server right after the answer, before the save
  that runs after it, so no file was written. `resume.py` now waits for the "KV saved to disk" line. The 0.8.1 file
  in `bad_first_try/B` was still a valid case (ignored by B, prompt read again, same answer).
- The first `pcheck-nosplitk` runs failed at once (a shell error in check.sh, exit 127) and were run again at the end.
