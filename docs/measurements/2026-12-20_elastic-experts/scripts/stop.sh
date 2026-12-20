#!/usr/bin/env bash
# stops only the server this folder started
W=$(cat /f/Claude-Data/F--GitHub-Inference/strata-opt/tmp/server.winpid 2>/dev/null)
[ -n "$W" ] && taskkill //PID $W //F >/dev/null 2>&1
rm -f /f/Claude-Data/F--GitHub-Inference/strata-opt/tmp/server.winpid
sleep 6
