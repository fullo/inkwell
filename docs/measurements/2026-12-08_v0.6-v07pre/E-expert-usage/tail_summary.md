# Tail share of expert choices (Inkwell v0.6.0, precise mode, NVFP4, from E/e_telemetry_final.json)

Source: one request (kvdisk.rs + comment instruction, 3,629 prompt tokens, 800 generated, temperature 0). Visits of the same layer (layers 6-17, 3 passes) are summed: 24 layers x 128 experts. Script: scripts/tail_share.py.

## Generation (decode, 800 tokens)

Total choices: 307,200 (check: tokens x 48 visits x 8).

### 1. Per layer: share of the layer's choices on its least used experts

| | 14 least used (11%) | 19 least used (15%) | 32 least used (25%) | experts with 0 choices |
|---|---|---|---|---|
| median (min - max) over 24 layers | 0.28% (0.00% - 1.92%) | 0.61% (0.00% - 3.11%) | 2.20% (0.23% - 6.97%) | 3 (0 - 20) |

| layer | visits | choices | 14 least | 19 least | 32 least | zero |
|---|---|---|---|---|---|---|
| 0 | 1 | 6,400 | 1.47% | 2.42% | 5.69% | 1 |
| 1 | 1 | 6,400 | 0.84% | 1.56% | 4.22% | 1 |
| 2 | 1 | 6,400 | 1.88% | 3.11% | 6.97% | 0 |
| 3 | 1 | 6,400 | 1.88% | 3.06% | 6.95% | 0 |
| 4 | 1 | 6,400 | 1.92% | 2.97% | 6.47% | 0 |
| 5 | 1 | 6,400 | 1.67% | 2.83% | 6.55% | 1 |
| 6 | 3 | 19,200 | 1.02% | 1.73% | 4.87% | 0 |
| 7 | 3 | 19,200 | 0.29% | 0.60% | 2.26% | 3 |
| 8 | 3 | 19,200 | 0.08% | 0.25% | 1.11% | 8 |
| 9 | 3 | 19,200 | 0.04% | 0.12% | 0.98% | 8 |
| 10 | 3 | 19,200 | 0.20% | 0.47% | 1.52% | 4 |
| 11 | 3 | 19,200 | 0.05% | 0.23% | 1.06% | 8 |
| 12 | 3 | 19,200 | 0.96% | 1.64% | 4.25% | 1 |
| 13 | 3 | 19,200 | 0.29% | 0.61% | 2.14% | 1 |
| 14 | 3 | 19,200 | 0.28% | 0.54% | 1.78% | 3 |
| 15 | 3 | 19,200 | 0.28% | 0.47% | 1.39% | 3 |
| 16 | 3 | 19,200 | 0.22% | 0.62% | 2.69% | 4 |
| 17 | 3 | 19,200 | 0.20% | 0.44% | 1.49% | 3 |
| 18 | 1 | 6,400 | 0.00% | 0.00% | 0.23% | 20 |
| 19 | 1 | 6,400 | 0.08% | 0.22% | 1.23% | 9 |
| 20 | 1 | 6,400 | 0.23% | 0.55% | 1.91% | 6 |
| 21 | 1 | 6,400 | 0.17% | 0.53% | 1.92% | 9 |
| 22 | 1 | 6,400 | 0.27% | 0.64% | 2.30% | 7 |
| 23 | 1 | 6,400 | 1.09% | 1.81% | 4.14% | 2 |

### 2. Global (all 24 x 128 = 3,072 experts, equal weight)

- 11% least used (338 experts): **0.27%** of all choices
- 15% least used (461 experts): **0.59%** of all choices

### 3. Today: share of choices on the layers with experts in RAM

- Layers with host_expert_bytes != 0: [0, 1, 2, 18, 19]. Their whole-layer share: **10.42%** of all choices.
  - layer 0: 6,400 choices = 2.08%; in RAM 2,985,984 of 4,478,976 bytes per expert (67% of each expert's weights)
  - layer 1: 6,400 choices = 2.08%; in RAM 2,985,984 of 4,478,976 bytes per expert (67% of each expert's weights)
  - layer 2: 6,400 choices = 2.08%; in RAM 2,985,984 of 4,478,976 bytes per expert (67% of each expert's weights)
  - layer 18: 6,400 choices = 2.08%; in RAM 2,985,984 of 4,478,976 bytes per expert (67% of each expert's weights)
  - layer 19: 6,400 choices = 2.08%; in RAM 2,985,984 of 4,478,976 bytes per expert (67% of each expert's weights)

## Prompt reading (prefill, 3,629 tokens)

Total choices: 1,393,536 (check: tokens x 48 visits x 8).

### 1. Per layer: share of the layer's choices on its least used experts

| | 14 least used (11%) | 19 least used (15%) | 32 least used (25%) | experts with 0 choices |
|---|---|---|---|---|
| median (min - max) over 24 layers | 0.20% (0.00% - 2.40%) | 0.46% (0.03% - 3.66%) | 1.52% (0.22% - 7.56%) | 1 (0 - 15) |

| layer | visits | choices | 14 least | 19 least | 32 least | zero |
|---|---|---|---|---|---|---|
| 0 | 1 | 29,032 | 1.34% | 2.35% | 5.59% | 1 |
| 1 | 1 | 29,032 | 1.30% | 2.38% | 6.00% | 0 |
| 2 | 1 | 29,032 | 1.63% | 2.69% | 6.57% | 0 |
| 3 | 1 | 29,032 | 2.15% | 3.37% | 7.56% | 0 |
| 4 | 1 | 29,032 | 2.40% | 3.66% | 7.41% | 0 |
| 5 | 1 | 29,032 | 1.36% | 2.28% | 5.34% | 0 |
| 6 | 3 | 87,096 | 0.65% | 1.13% | 3.07% | 0 |
| 7 | 3 | 87,096 | 0.22% | 0.44% | 1.63% | 1 |
| 8 | 3 | 87,096 | 0.08% | 0.20% | 0.92% | 3 |
| 9 | 3 | 87,096 | 0.07% | 0.16% | 0.66% | 3 |
| 10 | 3 | 87,096 | 0.16% | 0.36% | 1.14% | 2 |
| 11 | 3 | 87,096 | 0.09% | 0.23% | 1.14% | 1 |
| 12 | 3 | 87,096 | 0.64% | 1.12% | 2.68% | 0 |
| 13 | 3 | 87,096 | 0.26% | 0.55% | 1.79% | 1 |
| 14 | 3 | 87,096 | 0.19% | 0.38% | 1.30% | 1 |
| 15 | 3 | 87,096 | 0.17% | 0.33% | 1.00% | 0 |
| 16 | 3 | 87,096 | 0.27% | 0.47% | 1.41% | 0 |
| 17 | 3 | 87,096 | 0.23% | 0.42% | 1.15% | 1 |
| 18 | 1 | 29,032 | 0.00% | 0.03% | 0.22% | 15 |
| 19 | 1 | 29,032 | 0.12% | 0.26% | 0.94% | 3 |
| 20 | 1 | 29,032 | 0.09% | 0.22% | 1.14% | 2 |
| 21 | 1 | 29,032 | 0.18% | 0.48% | 1.67% | 4 |
| 22 | 1 | 29,032 | 0.05% | 0.22% | 1.17% | 7 |
| 23 | 1 | 29,032 | 0.19% | 0.57% | 1.99% | 6 |

### 2. Global (all 24 x 128 = 3,072 experts, equal weight)

- 11% least used (338 experts): **0.21%** of all choices
- 15% least used (461 experts): **0.45%** of all choices

### 3. Today: share of choices on the layers with experts in RAM

- Layers with host_expert_bytes != 0: [0, 1, 2, 18, 19]. Their whole-layer share: **10.42%** of all choices.
  - layer 0: 29,032 choices = 2.08%; in RAM 2,985,984 of 4,478,976 bytes per expert (67% of each expert's weights)
  - layer 1: 29,032 choices = 2.08%; in RAM 2,985,984 of 4,478,976 bytes per expert (67% of each expert's weights)
  - layer 2: 29,032 choices = 2.08%; in RAM 2,985,984 of 4,478,976 bytes per expert (67% of each expert's weights)
  - layer 18: 29,032 choices = 2.08%; in RAM 2,985,984 of 4,478,976 bytes per expert (67% of each expert's weights)
  - layer 19: 29,032 choices = 2.08%; in RAM 2,985,984 of 4,478,976 bytes per expert (67% of each expert's weights)

## Note on the RAM state
- The server log of this run said `weights in RAM (PCIe): 5 expert tensors, 1.78 GiB`: 5 tensors over 5 layers, so each of these layers has only one of its expert tensors in RAM (the percentage per expert above), not the whole layer. Section 3 reports the share of the whole layer, as asked: every choice on those layers reads that part of the expert over PCIe.
- This is the server's state (KV mix, 64K context, 1.78 GiB in RAM), not that of measurement A (KV q8, 32K, 4 tensors, 1.42 GiB).
- The whole-layer share in section 3 does not depend on the routing: every token chooses 8 experts at every visit, so a layer
  with one visit always gets 1/48 of the choices (2.08%), and the 5 layers in RAM (each visited once) get 5/48 = 10.42%,
  in decode and in prefill alike. The per-expert tail shares in sections 1-2 are what the routing measures.
- One request only (kvdisk.rs); other prompts can route differently.
