param([string]$name, [string]$envs = "")
$d='F:\Claude-Data\F--GitHub-Inference\strata-bench'; $env:STRATA_DATA_DIR="$d\data"; $env:TMP="$d\tmp"; $env:TEMP="$d\tmp"
foreach ($kv in ($envs -split ' ' | Where-Object { $_ })) { $k,$v = $kv -split '=',2; Set-Item "env:$k" $v }
Set-Location "$d\data\terminal\0.1.85"
& "$d\data\terminal\current\python\python.exe" -m serve.server --engine strata --config "$d\cfg-$name.json" --host 127.0.0.1 --port 8090 --parallel 1 *> "$d\raw\server-$name.log"
