## Every run

| run | exit | VRAM others before (MiB) | weights in RAM line | chunk | top-1 | ΔNLL | prompt tok/s | gen tok/s | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|
| step0/nv_f16_nosplitk_run1 | 0 | 1415 | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9732 | +0.00125 | | | |
| step0/nv_f16_nosplitk_run2 | 0 | 1415 | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9732 | +0.00125 | | | |
| step0/nv_f16_run1 | 0 | 1689 | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9734 | +0.00207 | | | |
| step0/nv_f16_run2 | 0 | 1562 | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9728 | +0.00178 | | | |
| step0/nv_f16_run3 | 0 | 1562 | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9734 | +0.00208 | | | |
| step0/nv_q8_run1 | 0 | 1562 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9733 | +0.00112 | | | |
| step0/nv_q8_run2 | 0 | 1415 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9736 | +0.00049 | | | |
| step0/nv_q8_run3 | 0 | 1415 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9728 | +0.00155 | | | |
| step2/A_N10_probe | 0 | 1415 | none | 512 | | | 1448.1 | 66.82 | 15.31 |
| step2/A_N7_probe | 0 | 1415 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1206.8 | 59.20 | 15.28 |
| step2/A_N8_probe | 0 | 1415 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1214.3 | 59.66 | 15.19 |
| step2/A_N9_probe | 0 | 1415 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1209.4 | 59.66 | 15.06 |
| step3/A_N10/matrix_q8_128k_run1 | 0 | 1447 | 6 expert tensors, 1.64 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 571.9 | 36.44 | 15.28 |
| step3/A_N10/matrix_q8_128k_run2 | 0 | 1447 | 6 expert tensors, 1.64 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 571.6 | 36.43 | 15.28 |
| step3/A_N10/matrix_q8_128k_run3 | 0 | 1447 | 6 expert tensors, 1.64 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 572.2 | 36.43 | 15.28 |
| step3/A_N10/matrix_q8_32k_pt1024_run1 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1489.0 | 59.65 | 15.41 |
| step3/A_N10/matrix_q8_32k_pt1024_run2 | 0 | 1447 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1485.7 | 59.72 | 15.41 |
| step3/A_N10/matrix_q8_32k_pt1024_run3 | 0 | 1447 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1486.9 | 59.73 | 15.41 |
| step3/A_N10/matrix_q8_32k_run1 | 0 | 1479 | none | 512 | | | 1448.9 | 66.77 | 15.35 |
| step3/A_N10/matrix_q8_32k_run2 | 0 | 1479 | none | 512 | | | 1446.9 | 66.80 | 15.35 |
| step3/A_N10/matrix_q8_32k_run3 | 0 | 1479 | none | 512 | | | 1447.0 | 66.80 | 15.35 |
| step3/A_N10/ppl_f16_nosplitk_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9661 | +0.00414 | | | |
| step3/A_N10/ppl_f16_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9675 | +0.00404 | | | |
| step3/A_N10/ppl_f16_run2 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9664 | +0.00411 | | | |
| step3/A_N10/ppl_f16_run3 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9671 | +0.00345 | | | |
| step3/A_N10/ppl_q8_run1 | 0 | 1479 | none | 512 | 0.9668 | +0.00303 | | | |
| step3/A_N10/ppl_q8_run2 | 0 | 1479 | none | 512 | 0.9663 | +0.00390 | | | |
| step3/A_N10/ppl_q8_run3 | 0 | 1479 | none | 512 | 0.9669 | +0.00391 | | | |
| step3/B_N10/matrix_q8_128k_run1 | 0 | 1479 | 5 expert tensors, 1.78 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 659.0 | 35.58 | 15.31 |
| step3/B_N10/matrix_q8_128k_run2 | 0 | 1479 | 5 expert tensors, 1.78 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 658.4 | 35.58 | 15.31 |
| step3/B_N10/matrix_q8_128k_run3 | 0 | 1479 | 5 expert tensors, 1.78 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 658.2 | 35.58 | 15.31 |
| step3/B_N10/matrix_q8_32k_pt1024_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1313.5 | 54.36 | 15.22 |
| step3/B_N10/matrix_q8_32k_pt1024_run2 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1312.3 | 54.36 | 15.22 |
| step3/B_N10/matrix_q8_32k_pt1024_run3 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1311.8 | 54.37 | 15.22 |
| step3/B_N10/matrix_q8_32k_run1 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1223.3 | 60.23 | 15.16 |
| step3/B_N10/matrix_q8_32k_run2 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1224.1 | 60.25 | 15.16 |
| step3/B_N10/matrix_q8_32k_run3 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1225.2 | 60.25 | 15.16 |
| step3/B_N10/ppl_f16_nosplitk_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9650 | +0.00185 | | | |
| step3/B_N10/ppl_f16_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9649 | +0.00198 | | | |
| step3/B_N10/ppl_f16_run2 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9647 | +0.00182 | | | |
| step3/B_N10/ppl_f16_run3 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9647 | +0.00209 | | | |
| step3/B_N10/ppl_q8_run1 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9648 | +0.00241 | | | |
| step3/B_N10/ppl_q8_run2 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9643 | +0.00206 | | | |
| step3/B_N10/ppl_q8_run3 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9638 | +0.00214 | | | |
| step3/C_N10/matrix_q8_32k_run1 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1212.0 | 59.67 | 15.10 |
| step3/C_N10/matrix_q8_32k_run2 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1213.1 | 59.68 | 15.10 |
| step3/C_N10/matrix_q8_32k_run3 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1213.2 | 59.68 | 15.10 |
| step3/C_N10/ppl_f16_nosplitk_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9665 | +0.00457 | | | |
| step3/C_N10/ppl_f16_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9670 | +0.00498 | | | |
| step3/C_N10/ppl_f16_run2 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9667 | +0.00401 | | | |
| step3/C_N10/ppl_f16_run3 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9673 | +0.00343 | | | |
| step3/C_N10/ppl_q8_run1 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9668 | +0.00401 | | | |
| step3/C_N10/ppl_q8_run2 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9668 | +0.00366 | | | |
| step3/C_N10/ppl_q8_run3 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9671 | +0.00436 | | | |
| step4/iq3_matrix_q8_32k_run1 | 0 | 1479 | none | 2048 | | | 1865.6 | 68.55 | 14.63 |
| step4/iq3_matrix_q8_32k_run2 | 0 | 1479 | none | 2048 | | | 1863.3 | 68.57 | 14.63 |
| step4/iq3_matrix_q8_32k_run3 | 0 | 1479 | none | 2048 | | | 1863.9 | 68.57 | 14.63 |
| step4/iq3_ppl_f16_nosplitk_run1 | 0 | 1479 | none | 2048 | 0.9605 | +0.00588 | | | |
| step4/iq3_ppl_f16_run1 | 0 | 1479 | none | 2048 | 0.9583 | +0.00634 | | | |
| step4/iq3_ppl_f16_run2 | 0 | 1479 | none | 2048 | 0.9589 | +0.00587 | | | |
| step4/iq3_ppl_f16_run3 | 0 | 1479 | none | 2048 | 0.9598 | +0.00637 | | | |
| step4/iq3_ppl_q8_run1 | 0 | 1479 | none | 2048 | 0.9589 | +0.00588 | | | |
| step4/iq3_ppl_q8_run2 | 0 | 1479 | none | 2048 | 0.9598 | +0.00595 | | | |
| step4/iq3_ppl_q8_run3 | 0 | 1479 | none | 2048 | 0.9591 | +0.00591 | | | |
| step4/nvfp4_matrix_q8_32k_run1 | 0 | 1479 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 819.3 | 44.96 | 15.38 |
| step4/nvfp4_matrix_q8_32k_run2 | 0 | 1479 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 816.7 | 45.00 | 15.38 |
| step4/nvfp4_matrix_q8_32k_run3 | 0 | 1479 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 818.0 | 45.00 | 15.38 |

## Median (min-max) per group

| group | runs | top-1 | ΔNLL | prompt tok/s | gen tok/s | weights in RAM line |
|---|---|---|---|---|---|---|
| step0/nv_f16_nosplitk | 2 | 97.32% (97.32%-97.32%) | +0.00125 (+0.00125-+0.00125) | | | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) |
| step0/nv_f16 | 3 | 97.34% (97.28%-97.34%) | +0.00207 (+0.00178-+0.00208) | | | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) |
| step0/nv_q8 | 3 | 97.33% (97.28%-97.36%) | +0.00112 (+0.00049-+0.00155) | | | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) |
| step2/A_N10_probe | 1 | | | 1448.1 (1448.1-1448.1) | 66.82 (66.82-66.82) | none (chunk 512) |
| step2/A_N7_probe | 1 | | | 1206.8 (1206.8-1206.8) | 59.20 (59.20-59.20) | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) (chunk 512) |
| step2/A_N8_probe | 1 | | | 1214.3 (1214.3-1214.3) | 59.66 (59.66-59.66) | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) (chunk 512) |
| step2/A_N9_probe | 1 | | | 1209.4 (1209.4-1209.4) | 59.66 (59.66-59.66) | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) (chunk 512) |
| step3/A_N10/matrix_q8_128k | 3 | | | 571.9 (571.6-572.2) | 36.43 (36.43-36.44) | 6 expert tensors, 1.64 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) (chunk 512) |
| step3/A_N10/matrix_q8_32k_pt1024 | 3 | | | 1486.9 (1485.7-1489.0) | 59.72 (59.65-59.73) | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) (chunk 1024) |
| step3/A_N10/matrix_q8_32k | 3 | | | 1447.0 (1446.9-1448.9) | 66.80 (66.77-66.80) | none (chunk 512) |
| step3/A_N10/ppl_f16_nosplitk | 1 | 96.61% (96.61%-96.61%) | +0.00414 (+0.00414-+0.00414) | | | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) |
| step3/A_N10/ppl_f16 | 3 | 96.71% (96.64%-96.75%) | +0.00404 (+0.00345-+0.00411) | | | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) |
| step3/A_N10/ppl_q8 | 3 | 96.68% (96.63%-96.69%) | +0.00390 (+0.00303-+0.00391) | | | none |
| step3/B_N10/matrix_q8_128k | 3 | | | 658.4 (658.2-659.0) | 35.58 (35.58-35.58) | 5 expert tensors, 1.78 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) (chunk 512) |
| step3/B_N10/matrix_q8_32k_pt1024 | 3 | | | 1312.3 (1311.8-1313.5) | 54.36 (54.36-54.37) | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) (chunk 1024) |
| step3/B_N10/matrix_q8_32k | 3 | | | 1224.1 (1223.3-1225.2) | 60.25 (60.23-60.25) | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) (chunk 512) |
| step3/B_N10/ppl_f16_nosplitk | 1 | 96.50% (96.50%-96.50%) | +0.00185 (+0.00185-+0.00185) | | | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) |
| step3/B_N10/ppl_f16 | 3 | 96.47% (96.47%-96.49%) | +0.00198 (+0.00182-+0.00209) | | | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) |
| step3/B_N10/ppl_q8 | 3 | 96.43% (96.38%-96.48%) | +0.00214 (+0.00206-+0.00241) | | | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) |
| step3/C_N10/matrix_q8_32k | 3 | | | 1213.1 (1212.0-1213.2) | 59.68 (59.67-59.68) | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) (chunk 512) |
| step3/C_N10/ppl_f16_nosplitk | 1 | 96.65% (96.65%-96.65%) | +0.00457 (+0.00457-+0.00457) | | | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) |
| step3/C_N10/ppl_f16 | 3 | 96.70% (96.67%-96.73%) | +0.00401 (+0.00343-+0.00498) | | | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) |
| step3/C_N10/ppl_q8 | 3 | 96.68% (96.68%-96.71%) | +0.00401 (+0.00366-+0.00436) | | | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) |
| step4/iq3_matrix_q8_32k | 3 | | | 1863.9 (1863.3-1865.6) | 68.57 (68.55-68.57) | none (chunk 2048) |
| step4/iq3_ppl_f16_nosplitk | 1 | 96.05% (96.05%-96.05%) | +0.00588 (+0.00588-+0.00588) | | | none |
| step4/iq3_ppl_f16 | 3 | 95.89% (95.83%-95.98%) | +0.00634 (+0.00587-+0.00637) | | | none |
| step4/iq3_ppl_q8 | 3 | 95.91% (95.89%-95.98%) | +0.00591 (+0.00588-+0.00595) | | | none |
| step4/nvfp4_matrix_q8_32k | 3 | | | 818.0 (816.7-819.3) | 45.00 (44.96-45.00) | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) (chunk 512) |
