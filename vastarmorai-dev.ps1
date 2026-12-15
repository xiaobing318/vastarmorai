#requires -Version 5.1
# Use the literal arguments rather than PowerShell's case-insensitive parameter binder.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Stop-InvalidArguments {
    [Console]::Error.WriteLine('Invalid arguments. Run .\vastarmorai-dev.ps1 --Help.')
    exit 2
}

$Scripts = Join-Path $PSScriptRoot 'scripts'
$Options = Get-Content -LiteralPath (Join-Path $Scripts 'dev-options.txt') -Encoding UTF8
if ($args.Count -eq 0 -or ($args.Count -eq 1 -and $args[0] -ceq '--Help')) {
    Write-Output 'Usage: .\vastarmorai-dev.ps1 <one operation> [options]'
    Write-Output $Options
    Write-Output 'Choose either --BuildConfig or --SkipSync, and either --RuntimeConfig or --InstallDir.'
    exit 0
}

$Syntax = [hashtable]::new([StringComparer]::Ordinal)
$Supplied = [hashtable]::new([StringComparer]::Ordinal)
$TakesValue = [hashtable]::new([StringComparer]::Ordinal)
foreach ($Line in $Options) {
    $Words = ($Line -replace '[\[\]]', '') -split ' '
    $Syntax[$Words[0]] = $Line
    for ($i = 1; $i -lt $Words.Count; $i++) {
        if ($Words[$i] -cmatch '^[A-Z]+$') { $TakesValue[$Words[$i - 1]] = $true }
    }
}
$Operation = ''
$Forward = @()
for ($i = 0; $i -lt $args.Count; $i++) {
    $Key = [string]$args[$i]
    if ($Key -cnotmatch '^--[A-Z][a-zA-Z0-9]*$' -or $Supplied.ContainsKey($Key)) {
        Stop-InvalidArguments
    }
    $Supplied[$Key] = $true
    if ($Syntax.ContainsKey($Key)) {
        if ($Operation) { Stop-InvalidArguments }
        $Operation = $Key
    } else {
        if ($Key -cne '--InstallDir') { $Forward += $Key }
        if ($TakesValue.ContainsKey($Key)) {
            $i++
            if ($i -ge $args.Count -or [string]::IsNullOrWhiteSpace($args[$i]) -or
                ([string]$args[$i]).StartsWith('-')) { Stop-InvalidArguments }
            $Supplied[$Key] = [string]$args[$i]
            if ($Key -cne '--InstallDir') { $Forward += [string]$args[$i] }
        }
    }
}
if (-not $Operation -or $Operation -ceq '--Help') { Stop-InvalidArguments }
$Allowed = ($Syntax[$Operation] -replace '[\[\]]', '') -split ' '
foreach ($Key in $Supplied.Keys) {
    if ($Key -cnotin $Allowed) { Stop-InvalidArguments }
}
foreach ($Word in ($Syntax[$Operation] -split ' ')) {
    if ($Word.StartsWith('--') -and -not $Supplied.ContainsKey($Word)) { Stop-InvalidArguments }
}
if (($Supplied['--SkipSync'] -and $Supplied['--BuildConfig']) -or
    ($Supplied['--InstallDir'] -and $Supplied['--RuntimeConfig'])) { Stop-InvalidArguments }

if ($Supplied['--SkipBrowser'] -and ($env:GITHUB_ACTIONS -eq 'true' -or $env:CI -in 'true', '1')) {
    Stop-InvalidArguments
}
try {
    if ($Supplied['--InstallDir']) {
        $Directory = Get-Item -LiteralPath $Supplied['--InstallDir'] -Force
        if (-not $Directory.PSIsContainer) { throw 'Expected an installation directory.' }
        for ($Part = $Directory; $null -ne $Part; $Part = $Part.Parent) {
            if ($Part.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked directory: $Part" }
        }
        foreach ($Name in @('vastarmorai-cli.exe', 'vastarmorai.json')) {
            $File = Join-Path $Directory.FullName $Name
            if (Test-Path -LiteralPath $File) {
                $Item = Get-Item -LiteralPath $File -Force
                if ($Item.PSIsContainer -or ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    throw "Unexpected installation file: $File"
                }
            }
        }
        $Program = Join-Path $Supplied['--InstallDir'] 'vastarmorai-cli.exe'
        if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) { throw "Missing executable: $Program" }
        & $Program $Operation @Forward
        exit $LASTEXITCODE
    }
    $Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if ($Operation -notin '--Setup', '--Check' -and -not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        throw 'Run .\vastarmorai-dev.ps1 --Setup first.'
    }
    $Bootstrap = @{}
    if ($Supplied['--BuildConfig']) { $Bootstrap.Config = $Supplied['--BuildConfig'] }
    if ($Supplied['--RecreateVenv']) { $Bootstrap.RecreateVenv = $true }
    if ($Operation -in '--Check', '--Dev') {
        & (Join-Path $Scripts 'setup-dev-environment.ps1') -Check @Bootstrap
        if ($LASTEXITCODE -ne 0 -or $Operation -eq '--Check') { exit $LASTEXITCODE }
    }
    if ($Operation -in '--Setup', '--Build', '--BuildUi', '--Dev') {
        # Only the writer's dedicated process belongs to the build job, never the caller's terminal.
        $Request = @{ Operation = $Operation; Forward = $Forward; Bootstrap = $Bootstrap }
        $Bytes = [Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject $Request -Compress))
        $Worker = Join-Path $Scripts 'invoke-locked-build.ps1'
        $Shell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
        & $Shell -NoProfile -NonInteractive -File $Worker ([Convert]::ToBase64String($Bytes))
    } else {
        & $Python -I -B -X utf8 (Join-Path $Scripts 'dev-commands.py') $Operation @Forward
    }
    if ($LASTEXITCODE -eq -1073741510) { exit 130 }
    exit $LASTEXITCODE
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
