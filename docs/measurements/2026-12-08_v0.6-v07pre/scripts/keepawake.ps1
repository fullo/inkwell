# keeps the system awake while F:\claude\v07pre\scripts\keepawake.run exists (no permanent setting changed)
Add-Type -Namespace W -Name K -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$flag = 'F:\claude\v07pre\scripts\keepawake.run'
Set-Content $flag $PID
while (Test-Path $flag) { [void][W.K]::SetThreadExecutionState([uint32]'0x80000001'); Start-Sleep 30 }
[void][W.K]::SetThreadExecutionState([uint32]'0x80000000')
