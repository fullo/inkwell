#!/bin/bash
. /f/claude/ctxauto/scripts/lib.sh
BASE=${BASE:-$(vram)}; echo "desktop vram base: $BASE MiB"
for pt in 512 1024; do for r in 1 2 3; do matrix c98304_pt${pt}_r$r 98304 INKWELL_PT=$pt; done; done
for pt in 512 1024 2048; do for r in 1 2 3; do matrix c32768_pt${pt}_r$r 32768 INKWELL_PT=$pt; done; done
