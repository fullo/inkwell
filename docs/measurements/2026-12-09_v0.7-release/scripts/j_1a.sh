#!/bin/bash
# Measure J 1a: v0.7 release (perf/stage-experts f4d8d76), precise NVFP4, defaults (expert profile, 128 MB copy buffers).
source /f/claude/v07pre/H/scripts/j_lib.sh
J=/f/claude/v07pre/J; mkdir -p $J/1a
nvidia-smi > $J/nvidia_smi_before.txt
for r in 1 2 3; do matrix $J/1a/q8_64k_run$r "$NV" q8 65536; done
for r in 1 2 3; do matrix $J/1a/q8_128k_run$r "$NV" q8 131072; done
for r in 1 2 3; do matrix $J/1a/q4_128k_run$r "$NV" q4 131072; done
echo J1A_DONE
