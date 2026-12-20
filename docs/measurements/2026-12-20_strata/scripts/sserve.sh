#!/usr/bin/env bash
# usage: sserve.sh NAME [env...]  starts Strata's server with cfg-NAME.json on port 8090 and waits until it answers
N=$1; shift
env "$@" powershell -NoProfile -ExecutionPolicy Bypass -File 'F:\Claude-Data\F--GitHub-Inference\strata-bench\scripts\sserve.ps1' -name $N > /dev/null 2>&1 &
for i in $(seq 1 120); do curl -sf -o /dev/null http://127.0.0.1:8090/v1/models && break; sleep 5; done
grep -h -E "Loaded|COMPACT|experts=|\[kv\]|prompt.cache|conversation" raw/engine-$N.log raw/server-$N.log 2>/dev/null | cut -c1-220 | head -12
