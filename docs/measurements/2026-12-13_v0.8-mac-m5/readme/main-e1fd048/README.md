# Check with main e1fd048

The data in the folder above were measured with main 6546f23. Main then moved to e1fd048 (#106), which
changes only the development commands `gpu-check`/`pcheck` (limits and PASS/FAIL) and adds `logprobs`:
the Metal engine is the same code. With the binary built at e1fd048 (`inkwell.sha256`), on 13 December:

- `gpu-check`, both models: the same logits as at 6546f23 (max|dlogit| 0.0034 and 0.0036), 13 of 13, PASS;
- `metal-gen --tokens 128`, three runs: 51.22 tok/s (IQ3) and 55.86 tok/s (IQ2), within 2% of 6546f23
  (52.25 and 56.39).

So the numbers of the README stay those of 6546f23.
