#!/usr/bin/env bash
cd /f/Claude-Data/F--GitHub-Inference/strata-bench
until grep -q "long done" raw/run.log; do sleep 30; done
scripts/run_f.sh > raw/run_f.out 2>&1
