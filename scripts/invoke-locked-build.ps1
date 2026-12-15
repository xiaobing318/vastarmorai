#requires -Version 5.1
# Executed by a dedicated PowerShell process so its job lifetime ends with the writer.
param([Parameter(Mandatory)][string]$Request)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Job = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($Request)) | ConvertFrom-Json
if ($Job.Operation -cnotin '--Setup', '--Dev', '--BuildUi', '--Build') { exit 2 }

# A private job prevents a terminated writer leaving npm, uv or PyInstaller running.
# Its non-inheritable handle is deliberately retained until this worker process exits.
Add-Type -TypeDefinition @'
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.ComponentModel;
public static class NativeBuildJob {
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern IntPtr CreateJobObject(IntPtr attributes, string name);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool SetInformationJobObject(IntPtr job, int kind, byte[] info, int size);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    public static void Attach() {
        if (IntPtr.Size != 8) throw new PlatformNotSupportedException("x64 PowerShell required.");
        var handle = CreateJobObject(IntPtr.Zero, null);
        // x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION, BasicLimitInformation.LimitFlags
        var info = new byte[144];
        BitConverter.GetBytes(0x2000).CopyTo(info, 16); // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if (handle == IntPtr.Zero || !SetInformationJobObject(handle, 9, info, info.Length)
            || !AssignProcessToJobObject(handle, Process.GetCurrentProcess().Handle))
            throw new Win32Exception(Marshal.GetLastWin32Error());
    }
}
'@
[NativeBuildJob]::Attach()
$Locks = Join-Path $Root '.build-tools\locks'
$Lock = Join-Path $Locks 'build.lock'
$UiLock = Join-Path $Locks 'ui.lock'
$Guard = $null
foreach ($Path in @((Join-Path $Root '.build-tools'), $Locks, $Lock, $UiLock)) {
    if ((Test-Path -LiteralPath $Path) -and
        ((Get-Item -Force -LiteralPath $Path).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Refusing a linked lock path: $Path"
    }
}
[void][IO.Directory]::CreateDirectory($Locks)
$Held = [IO.File]::Open($Lock, 'OpenOrCreate', 'ReadWrite', 'None')
try {
    if ($Job.Operation -ceq '--Setup') {
        $Guard = [IO.File]::Open($UiLock, 'OpenOrCreate', 'ReadWrite', 'ReadWrite')
        $Guard.Lock(0, 1)
        $Bootstrap = @{}
        foreach ($Property in $Job.Bootstrap.PSObject.Properties) {
            $Bootstrap[$Property.Name] = $Property.Value
        }
        & (Join-Path $PSScriptRoot 'setup-dev-environment.ps1') @Bootstrap
    } else {
        $Python = Join-Path $Root '.venv\Scripts\python.exe'
        $Forward = @($Job.Forward)
        & $Python -I -B -X utf8 (Join-Path $PSScriptRoot 'dev-commands.py') $Job.Operation @Forward
    }
    exit $LASTEXITCODE
} finally {
    if ($Guard) { $Guard.Dispose() }
    $Held.Dispose()
}
