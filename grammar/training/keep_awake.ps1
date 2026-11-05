Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class ExecState {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
[ExecState]::SetThreadExecutionState(0x80000001) | Out-Null
while ($true) {
    Start-Sleep -Seconds 60
    [ExecState]::SetThreadExecutionState(0x80000001) | Out-Null
}
