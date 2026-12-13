| case | 0.7.4 | 0.8 | change prompt / gen |
|---|---|---|---|
| precise NVFP4, q8, 32K code (A) | 1,268 / 59.8 (n=3) | 1,257 / 59.8 (n=3) | -0.8% / -0.0% |
| fast IQ3, q8, 32K (C) | 1,885 / 68.0 (n=1) | 1,884 / 67.9 (n=1) | -0.1% / -0.1% |
| fast IQ3, q4, 32K (C) | 1,896 / 71.1 (n=1) | 1,893 / 70.9 (n=1) | -0.2% / -0.3% |
| fast IQ3, mix, 32K (C) | 1,891 / 70.3 (n=1) | 1,890 / 70.2 (n=1) | -0.0% / -0.1% |
| fast IQ3, q8, 128K (C) | 1,336 / 52.5 (n=1) | 1,333 / 52.5 (n=1) | -0.2% / -0.1% |
| fast IQ3, q4, 128K (C) | 1,476 / 60.0 (n=1) | 1,476 / 59.9 (n=1) | +0.0% / -0.2% |
| fast IQ3, mix, 128K (C) | 1,473 / 58.7 (n=1) | 1,472 / 58.6 (n=1) | -0.0% / -0.1% |
| fast IQ3, q8, 256K (C) | 788 / 37.8 (n=3) | 784 / 37.8 (n=3) | -0.5% / -0.1% |
| fast IQ3, q4, 256K (C) | 931 / 50.5 (n=1) | 927 / 50.5 (n=1) | -0.5% / -0.0% |
| fast IQ3, mix, 256K (C) | 929 / 48.8 (n=1) | 934 / 48.6 (n=1) | +0.6% / -0.3% |
| public requests a,b,d,e,f, mean (B) | 1,340 / 68.8 (n=3) | 1,285 / 66.6 (n=3) | -4.1% / -3.2% |
| public-c, I promessi sposi (B) | 1,352 / 68.0 (n=3) | 1,307 / 65.7 (n=3) | -3.4% / -3.4% |

0.7.4 resume q8: first request 124.3 s
0.7.4 resume q8: start 7.24 s, answer 2.9 s, total 10.1 s, cache 3.04 GB, cached 130657 of 130672
0.7.4 resume q4: first request 98.99 s
0.7.4 resume q4: start 7.21 s, answer 2.9 s, total 10.1 s, cache 2.73 GB, cached 130657 of 130672
0.8 resume q8: first request 117.43 s
0.8 resume q8: start 53.62 s, answer 11.78 s, total 65.4 s, cache 3.04 GB, cached 130657 of 130672
0.8 resume q4: first request 94.02 s
0.8 resume q4: start 52.71 s, answer 19.72 s, total 72.4 s, cache 2.73 GB, cached 130657 of 130672
