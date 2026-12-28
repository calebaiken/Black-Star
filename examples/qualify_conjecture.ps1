#requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Python = (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'),
    [string]$OutputDirectory,
    [switch]$Panels
)

$ErrorActionPreference = 'Stop'
$command = Get-Command -Name $Python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $command) {
    throw "Cannot find '$Python'. Use the Windows CPU environment setup in CONJECTURE_LAB.md or pass -Python with its python.exe path."
}
$interpreter = $command.Source
$module = if ($Panels) { 'examples.qualify_panels' } else { 'examples.qualify_conjecture' }
$arguments = @('-m', $module)
if ($OutputDirectory) {
    $destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
    $arguments += @('--output', $destination)
}
Push-Location -LiteralPath (Join-Path $PSScriptRoot '..')
try {
    & $interpreter @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Qualification failed with Python exit code $LASTEXITCODE. See the run directory printed above."
    }
}
finally {
    Pop-Location
}
