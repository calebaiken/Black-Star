#requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Python = (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'),
    [string]$OutputDirectory
)

$ErrorActionPreference = 'Stop'
$interpreter = (Get-Command -Name $Python -CommandType Application -ErrorAction Stop).Source
$arguments = @('-m', 'examples.qualify_conjecture')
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
