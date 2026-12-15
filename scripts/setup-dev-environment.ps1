#requires -Version 5.1
<#
.SYNOPSIS
Prepare the project-local Python interpreter and locked dependencies.
#>
[CmdletBinding()]
param(
    [string]$Config,
    [switch]$Check,
    [switch]$Help,
    [switch]$RecreateVenv
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($Help) {
    Write-Output @'
Usage: .\vastarmorai-dev.ps1 --Setup [--BuildConfig PATH] [--RecreateVenv]
       .\vastarmorai-dev.ps1 --Check [--BuildConfig PATH]

  --BuildConfig PATH Configuration JSON (default: scripts/build-config.json).
                     Explicit relative paths are resolved from the caller's directory.
  --Check            Check the existing local tools and environment without downloads or writes.
  --RecreateVenv     Recreate an incompatible project .venv after ownership checks.
  --Help             Show this help without reading configuration or creating files.

Installs only under this project's .build-tools, .venv and build directories.
User/system PATH, shell profiles and Windows Python registry entries are not changed.
'@
    exit 0
}

$ProjectRoot = [IO.Path]::GetDirectoryName($PSScriptRoot)
$UvVersion = '0.13.7'
$UvSha256 = '0cdc5b38fe5a8168ed6a25814f5ba43c21d313dd3187314fccb37b7cec46e021'
$UvUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
$UvDirectory = Join-Path $ProjectRoot ".build-tools/uv/$UvVersion"
$UvPath = Join-Path $UvDirectory 'uv.exe'
$LogPath = $null
$TemporaryDirectory = $null
$TemporaryCreated = $false
$SavedEnvironment = @{}
$OldSecurityProtocol = [Net.ServicePointManager]::SecurityProtocol
$OldOutputEncoding = [Console]::OutputEncoding
$Utf8 = New-Object Text.UTF8Encoding($false)

function Write-BootstrapMessage {
    param([string]$Message)
    Write-Host $Message
    if ($script:LogPath) {
        [IO.File]::AppendAllText($script:LogPath, $Message + [Environment]::NewLine, $script:Utf8)
    }
}

function Assert-ObjectProperties {
    param($Value, [string]$Field, [string[]]$Required, [string[]]$Allowed)
    if ($Value -isnot [System.Management.Automation.PSCustomObject]) {
        throw "$Field must be a JSON object."
    }
    $names = @($Value.PSObject.Properties.Name)
    foreach ($name in $names) {
        if ($Allowed -cnotcontains $name) {
            throw "Unknown $Field field: $name"
        }
    }
    foreach ($name in $Required) {
        if ($names -cnotcontains $name) {
            throw "Missing $Field field: $name"
        }
    }
}

function Assert-ProjectPath {
    param([string]$Path)
    $full = [IO.Path]::GetFullPath($Path)
    $prefix = $script:ProjectRoot.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    if (-not $full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing a path outside the project: $full"
    }
    $current = $script:ProjectRoot
    $segments = $full.Substring($prefix.Length) -split '[\\/]'
    $candidates = @($current)
    foreach ($segment in $segments) {
        $current = Join-Path $current $segment
        $candidates += $current
    }
    foreach ($candidate in $candidates) {
        $item = Get-Item -LiteralPath $candidate -Force -ErrorAction SilentlyContinue
        if ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Refusing a linked project path (installDirectory or tool directory): $candidate"
        }
    }
    return $full
}

function Read-BootstrapConfiguration {
    param([string]$Path)
    $value = Get-Content -Raw -Encoding UTF8 -LiteralPath $Path | ConvertFrom-Json
    Assert-ObjectProperties $value 'configuration' @('configurationVersion', 'python', 'dependencyGroups') @('$schema', 'configurationVersion', 'python', 'dependencyGroups')
    if (@($value.PSObject.Properties.Name) -ccontains '$schema') {
        $references = @('./build-config.schema.json')
        if ($Path -ne (Join-Path $PSScriptRoot 'build-config.json')) {
            $references += @('./buildConfig.schema.json', './buildconfig.schema.json')
        }
        if ($value.'$schema' -isnot [string] -or $references -cnotcontains $value.'$schema') {
            throw 'Use ./build-config.schema.json for $schema.'
        }
    }
    if (($value.configurationVersion -isnot [int] -and $value.configurationVersion -isnot [long]) -or $value.configurationVersion -ne 1) {
        throw 'configurationVersion must be the integer 1.'
    }
    Assert-ObjectProperties $value.python 'python' @('version', 'installDirectory') @('version', 'installDirectory')
    if ($value.python.version -isnot [string] -or $value.python.version -cnotmatch '^3\.14\.(0|[1-9][0-9]*)\z') {
        throw 'python.version must be an exact stable Python 3.14 patch version, for example 3.14.6.'
    }
    if ($value.dependencyGroups -isnot [array]) {
        throw 'dependencyGroups must be an array containing dev and/or build, or an empty array.'
    }
    $seen = @{}
    foreach ($group in $value.dependencyGroups) {
        if ($group -isnot [string] -or @('dev', 'build') -cnotcontains $group -or $seen.ContainsKey($group)) {
            throw 'dependencyGroups only accepts unique dev and build entries.'
        }
        $seen[$group] = $true
    }
    $relative = $value.python.installDirectory
    if ($relative -isnot [string] -or $relative -match '[\\:\x00-\x1f\x7f]' -or $relative.StartsWith('/')) {
        throw 'python.installDirectory must be a relative project path using forward slashes.'
    }
    if ($relative.StartsWith('./', [StringComparison]::Ordinal)) {
        $relative = $relative.Substring(2)
    }
    $segments = @($relative -split '/')
    if ($segments.Length -lt 2 -or $segments[0] -cne '.build-tools' -or @('uv', 'jq', 'tmp', 'locks', 'ui', 'chat-ui', 'setup.lock') -contains $segments[1]) {
        throw 'python.installDirectory must be inside .build-tools and outside its reserved uv, jq, tmp, locks, ui, chat-ui and setup.lock paths.'
    }
    foreach ($segment in $segments) {
        if ($segment -in @('', '.', '..') -or $segment -match '[<>"|?*]' -or $segment.EndsWith('.') -or $segment.EndsWith(' ') -or $segment -match '^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]) *(\.|$)') {
            throw 'python.installDirectory contains an invalid path segment.'
        }
    }
    $installation = Assert-ProjectPath (Join-Path $script:ProjectRoot $relative)
    return [PSCustomObject]@{ Data = $value; InstallDirectory = $installation }
}

function Set-ProcessEnvironment {
    param([string]$Name, [AllowNull()][string]$Value)
    if (-not $script:SavedEnvironment.ContainsKey($Name)) {
        $script:SavedEnvironment[$Name] = [Environment]::GetEnvironmentVariable($Name, 'Process')
    }
    [Environment]::SetEnvironmentVariable($Name, $Value, 'Process')
}

function ConvertTo-NativeArgument {
    param([string]$Value)
    $escaped = [regex]::Replace($Value, '(\\*)"', '$1$1\"')
    $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
    return '"' + $escaped + '"'
}

function Invoke-BootstrapCommand {
    param([string]$Executable, [string[]]$Arguments, [switch]$Capture)
    Write-BootstrapMessage ('Command: ' + (@($Executable) + $Arguments | ConvertTo-Json -Compress))
    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = $Executable
    $info.Arguments = ($Arguments | ForEach-Object { ConvertTo-NativeArgument $_ }) -join ' '
    $info.WorkingDirectory = $script:ProjectRoot
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = $script:Utf8
    $info.StandardErrorEncoding = $script:Utf8
    $process = New-Object Diagnostics.Process
    $process.StartInfo = $info
    $started = $false
    try {
        if (-not $process.Start()) {
            throw "Could not start $Executable"
        }
        $started = $true
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        $stdout = $stdoutTask.GetAwaiter().GetResult()
        $stderr = $stderrTask.GetAwaiter().GetResult()
        if ($stdout) { Write-BootstrapMessage $stdout.TrimEnd() }
        if ($stderr) { Write-BootstrapMessage $stderr.TrimEnd() }
        if ($process.ExitCode -ne 0) {
            throw "Command failed with exit code $($process.ExitCode): $Executable"
        }
        if ($Capture) { return $stdout.Trim() }
    }
    finally {
        if ($started -and -not $process.HasExited) {
            # Cancel the owned child tree if execution is interrupted before it exits.
            $stopInfo = New-Object Diagnostics.ProcessStartInfo
            $stopInfo.FileName = Join-Path $env:SystemRoot 'System32/taskkill.exe'
            $stopInfo.Arguments = '/PID ' + $process.Id + ' /T /F'
            $stopInfo.UseShellExecute = $false
            $stopInfo.CreateNoWindow = $true
            $stopInfo.RedirectStandardOutput = $true
            $stopInfo.RedirectStandardError = $true
            $stop = $null
            try {
                $stop = [Diagnostics.Process]::Start($stopInfo)
                $stopOutput = $stop.StandardOutput.ReadToEndAsync()
                $stopError = $stop.StandardError.ReadToEndAsync()
                if (-not $stop.WaitForExit(10000)) { $stop.Kill() }
                if (-not $process.HasExited) { $process.Kill() }
                if (-not $process.WaitForExit(5000)) {
                    Write-Host "Owned bootstrap process did not exit after cancellation: $($process.Id)"
                }
            }
            catch {
                Write-Host ('Bootstrap process cleanup failed: ' + $_.Exception.Message)
                if (-not $process.HasExited) {
                    try { $process.Kill(); $null = $process.WaitForExit(5000) }
                    catch { Write-Host ('Could not stop bootstrap process: ' + $_.Exception.Message) }
                }
            }
            finally {
                if ($stop) { $stop.Dispose() }
            }
        }
        $process.Dispose()
    }
}

function Install-LocalUv {
    $script:TemporaryDirectory = Join-Path $script:ProjectRoot ('build/bootstrap-' + [Guid]::NewGuid().ToString('N'))
    $null = Assert-ProjectPath $script:TemporaryDirectory
    $null = New-Item -ItemType Directory -Path $script:TemporaryDirectory
    $script:TemporaryCreated = $true
    $archive = Join-Path $script:TemporaryDirectory 'uv.zip'
    $expanded = Join-Path $script:TemporaryDirectory 'expanded'
    Write-BootstrapMessage "Downloading uv $script:UvVersion from $script:UvUrl"
    [Net.ServicePointManager]::SecurityProtocol = $script:OldSecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing -Uri $script:UvUrl -OutFile $archive -TimeoutSec 120
    $actualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash.ToLowerInvariant()
    if ($actualHash -cne $script:UvSha256) {
        throw "uv archive SHA256 mismatch. Expected $script:UvSha256, received $actualHash"
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $expanded
    $binary = Join-Path $expanded 'uv.exe'
    if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) {
        throw 'The verified uv archive does not contain uv.exe.'
    }
    $null = Assert-ProjectPath $script:UvDirectory
    $null = New-Item -ItemType Directory -Path $script:UvDirectory -Force
    $null = Assert-ProjectPath $binary
    $null = Assert-ProjectPath $script:UvPath
    [IO.File]::Move($binary, $script:UvPath)
    Write-BootstrapMessage "Installed uv at $script:UvPath"
}

$exitCode = 1
try {
    if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitOperatingSystem) {
        throw 'vastarmorai-dev.ps1 requires x86_64 Windows. Use vastarmorai-dev.sh on Linux.'
    }
    $architecture = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    if ($architecture -ne 'AMD64') {
        throw "Only native x86_64 Windows is supported, received $architecture."
    }
    if ($Check -and $RecreateVenv) {
        throw '-Check cannot be combined with -RecreateVenv.'
    }
    if ([string]::IsNullOrWhiteSpace($Config)) {
        $Config = Join-Path $PSScriptRoot 'build-config.json'
    }
    $Config = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Config)
    $configuration = Read-BootstrapConfiguration $Config
    $null = Assert-ProjectPath $UvPath
    foreach ($relative in @('build', 'build/logs', 'build/cache/uv', 'build/cache/python', '.build-tools/tmp')) {
        $null = Assert-ProjectPath (Join-Path $ProjectRoot $relative)
    }
    [Console]::OutputEncoding = $Utf8
    if (-not $Check) {
        $logDirectory = Join-Path $ProjectRoot 'build/logs'
        $null = New-Item -ItemType Directory -Path $logDirectory -Force
        $LogPath = Join-Path $logDirectory ('build-config-' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8) + '.log')
        Write-BootstrapMessage "Writes: $ProjectRoot\.build-tools, $ProjectRoot\.venv, $ProjectRoot\build"
        Write-BootstrapMessage "Configuration: $Config"
        Write-BootstrapMessage "Log: $LogPath"
        if (-not (Test-Path -LiteralPath $UvPath -PathType Leaf)) { Install-LocalUv }
    }
    elseif (-not (Test-Path -LiteralPath $UvPath -PathType Leaf)) {
        throw "Local uv is missing: $UvPath. Run .\vastarmorai-dev.ps1 --Setup first."
    }
    # Ignore caller uv settings so project-local setup is reproducible and contained.
    foreach ($entry in [Environment]::GetEnvironmentVariables('Process').GetEnumerator()) {
        if ([string]$entry.Key -like 'UV_*') { Set-ProcessEnvironment ([string]$entry.Key) $null }
    }
    Set-ProcessEnvironment 'UV_PYTHON_INSTALL_DIR' $configuration.InstallDirectory
    Set-ProcessEnvironment 'UV_PYTHON_CACHE_DIR' (Join-Path $ProjectRoot 'build/cache/python')
    Set-ProcessEnvironment 'UV_CACHE_DIR' (Join-Path $ProjectRoot 'build/cache/uv')
    Set-ProcessEnvironment 'UV_PROJECT_ENVIRONMENT' (Join-Path $ProjectRoot '.venv')
    Set-ProcessEnvironment 'UV_PYTHON_BIN_DIR' (Join-Path $ProjectRoot '.build-tools/tmp')
    Set-ProcessEnvironment 'UV_PYTHON_INSTALL_BIN' 'false'
    Set-ProcessEnvironment 'UV_PYTHON_INSTALL_REGISTRY' 'false'
    Set-ProcessEnvironment 'UV_PYTHON_NO_REGISTRY' 'true'
    Set-ProcessEnvironment 'UV_NO_PROGRESS' '1'
    Set-ProcessEnvironment 'UV_PYTHON_DOWNLOADS' $(if ($Check) { 'never' } else { 'automatic' })
    Set-ProcessEnvironment 'PYTHONDONTWRITEBYTECODE' '1'
    Set-ProcessEnvironment 'PYTHONUTF8' '1'
    Set-ProcessEnvironment 'PYTHONHOME' $null
    Set-ProcessEnvironment 'PYTHONPATH' $null
    Set-ProcessEnvironment 'VIRTUAL_ENV' $null
    $actualVersion = Invoke-BootstrapCommand $UvPath @('--version') -Capture
    if ($actualVersion -notmatch ('^uv ' + [regex]::Escape($UvVersion) + '( |$)')) {
        throw "Local uv version differs from the pinned $UvVersion`: $actualVersion"
    }
    $pythonVersion = $configuration.Data.python.version
    if ($Check) {
        # Skip discovery, as uv initializes a cache even in offline mode.
        $python = Assert-ProjectPath (Join-Path $ProjectRoot '.venv/Scripts/python.exe')
        if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
            throw "Environment is not prepared: missing $python. Run .\vastarmorai-dev.ps1 --Setup first."
        }
    } else {
        Invoke-BootstrapCommand $UvPath @('python', 'install', $pythonVersion, '--no-bin', '--no-registry', '--no-config')
        $findArguments = @('python', 'find', '--managed-python', '--system', '--no-project', '--no-config', '--no-python-downloads', $pythonVersion)
        $python = Invoke-BootstrapCommand $UvPath $findArguments -Capture
        $python = Assert-ProjectPath $python
        $pythonPrefix = $configuration.InstallDirectory.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
        if (-not $python.StartsWith($pythonPrefix, [StringComparison]::OrdinalIgnoreCase)) {
            throw "Managed Python is outside python.installDirectory: $python"
        }
    }
    $helper = Join-Path $ProjectRoot 'scripts/build-config.py'
    $arguments = @('-I', '-B', '-X', 'utf8', $helper, '--config', $Config, '--uv', $UvPath)
    if ($Check) { $arguments += '--check' }
    if ($RecreateVenv) { $arguments += '--recreate-venv' }
    Invoke-BootstrapCommand $python $arguments
    Write-BootstrapMessage $(if ($Check) { 'Project environment check passed.' } else { 'Project environment is ready.' })
    $exitCode = 0
}
catch {
    $message = 'Environment setup failed: ' + $_.Exception.Message
    Write-Host $message -ForegroundColor Red
    if ($LogPath) {
        try {
            [IO.File]::AppendAllText($LogPath, $message + [Environment]::NewLine + $_.ToString() + [Environment]::NewLine + $_.ScriptStackTrace + [Environment]::NewLine, $Utf8)
            Write-Host "Diagnostics retained: $LogPath"
        }
        catch { Write-Host ('Could not write diagnostics: ' + $_.Exception.Message) }
    }
}
finally {
    foreach ($name in $SavedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $SavedEnvironment[$name], 'Process')
    }
    [Net.ServicePointManager]::SecurityProtocol = $OldSecurityProtocol
    [Console]::OutputEncoding = $OldOutputEncoding
    if ($TemporaryDirectory -and $TemporaryCreated) {
        try {
            $full = Assert-ProjectPath $TemporaryDirectory
            $buildRoot = [IO.Path]::GetFullPath((Join-Path $ProjectRoot 'build'))
            if ([IO.Path]::GetDirectoryName($full) -ne $buildRoot -or [IO.Path]::GetFileName($full) -notmatch '^bootstrap-[a-f0-9]{32}$') {
                throw "Refusing to remove an unexpected temporary directory: $full"
            }
            Remove-Item -LiteralPath $full -Recurse -Force
        }
        catch {
            Write-Host ('Temporary cleanup failed: ' + $_.Exception.Message)
            $exitCode = 1
        }
    }
}
exit $exitCode
