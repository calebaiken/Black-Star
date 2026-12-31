param(
    [ValidateSet("prepare", "pilot", "confirm")]
    [string]$Stage = "confirm",
    [string]$Config = "opencode-research/configs/opencode_confirm.json",
    [string]$Frozen = "opencode-research/results/frozen_tasks_confirm.json",
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
$env:NUMEXPR_NUM_THREADS = "2"

$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$python = Join-Path $repo ".venv\Scripts\python.exe"

$argsList = @("-u", "-m", "blackstar.skills.experiments", "--stage", $Stage, "--config", $Config, "--frozen", $Frozen)
if ($OutDir -ne "") {
    $argsList += @("--outdir", $OutDir)
}
if ($Stage -eq "pilot" -or $Stage -eq "confirm") {
    if ($env:OPENCODE_FORCE -eq "1") {
        $argsList += "--force"
    }
}

& $python @argsList
exit $LASTEXITCODE
