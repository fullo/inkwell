#!/usr/bin/env bash
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.Name -in 'strata-inkling.exe','inkwell.exe' -or (\$_.Name -eq 'python.exe' -and \$_.CommandLine -like '*serve.server*') } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
sleep 6
