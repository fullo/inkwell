## Why

## What changes

## Tests
<!-- Unit tests run by CI on Linux, Windows and macOS (no GPU). -->
- [ ] `cargo test --release` passes
- [ ] **A change to a GPU kernel** (CUDA `src/*.cu`, Metal `src/metal/`) or to its host code: the output of the
      numerical check against the CPU reference is in this PR, from the machine it was run on (`gpu-check` /
      `pcheck` on CUDA, `metal-test` on macOS; see docs/testing.md). A benchmark alone is not enough.
- [ ] A change to a file format or a parser (`gguf.rs`, `kvfile.rs`): tests with damaged input
