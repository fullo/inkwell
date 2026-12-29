param([string]$Out, [string]$ArgLine)
$exe = "F:\claude\b-qwen4\release\inkwell.exe"
$base = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
$p = Start-Process -FilePath $exe -ArgumentList $ArgLine -NoNewWindow -PassThru -RedirectStandardOutput "$Out.out" -RedirectStandardError "$Out.err"
$null = $p.Handle
$peakV = 0; $peakWS = 0; $peakPriv = 0
while (-not $p.HasExited) {
  $v = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if ($v -gt $peakV) { $peakV = $v }
  try { $p.Refresh(); if ($p.WorkingSet64 -gt $peakWS) { $peakWS = $p.WorkingSet64 }; if ($p.PrivateMemorySize64 -gt $peakPriv) { $peakPriv = $p.PrivateMemorySize64 } } catch {}
  Start-Sleep -Milliseconds 500
}
$p.WaitForExit()
@(
"gpu memory.used before start (MiB): $base",
"gpu memory.used peak during run (MiB): $peakV",
"process peak working set sampled (MiB): $([math]::Round($peakWS/1MB))",
"process peak private bytes sampled (MiB): $([math]::Round($peakPriv/1MB))",
"exit $($p.ExitCode)"
) | Out-File -Encoding utf8 "$Out.mem"
