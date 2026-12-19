# Reproduce Academy II on one CPU thread

Use the repository root. The [protocol](ACADEMY_II.md) specifies the
controls and the [short report](ACADEMY_II_REPORT.md) gives the original
results. These commands use PowerShell. They call the virtual environment
directly, so no activation script or change to execution policy is needed.
The measurements are from Linux x86-64. Windows runtime, memory use and
numerical identity require separate measurement.

## Environment and smoke check

Use a fresh checkout or the supplied source archive. For a Git checkout
start in its parent directory.

```powershell
git clone --branch research/academy-ii --single-branch https://github.com/calebaiken/Black-Star.git Black-Star
Set-Location .\Black-Star
```

Use the study checkout for the scripts, frozen banks and manifests. The
installed package alone omits the research records. This Python environment
matches the tested release versions. CPU PyTorch and the development extra
suffice for Academy II. The wider project's numerical tests use SciPy.

```powershell
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
& $py -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -e ".[dev,research]" "sympy==1.14.0" "numpy==2.5.5" "scipy==1.17.0" "jsonschema==4.26.0" "pytest==9.2.0" "ruff==0.17.8"
& $py -m pip check
& $py -m pytest -q tests/test_academy_ii_data.py
& $py -m blackstar.academy_ii.train runs/academy-smoke --method small_shuffle --seed 7 --smoke
Get-Content runs/academy-smoke/fit.json
& $py -m blackstar.academy_ii.reproduce
& $py -m ruff check .
& $py -m ruff format --check .
& $py -m pytest -q
```

The three-update fit validates and reopens `best.pt` and `last.pt`.
Inspect `peak_process_bytes` and `elapsed_with_reload` before the full
run. The evidence check verifies the lock and both compact score tables
without any weights or external sample. Choose fresh directories for all
runs. An existing output causes an error. Check the exit code of each
command before proceeding.

## Original evidence

The two optional ZIP files are delivered outside Git. Put them alongside
the repository. Keep the external archive and all its contents outside
every checkout. The external sample is released to the recipient to enable
reproduction. Anyone with those files should use a fresh key for future
claims. Do not use these answers for model choice.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| Academy-II-runs.zip | 428,555,308 | `3608ca15ecb2ddd50dbf3460d99ce4993658533a479d95953b9f279adf9e09ef` |
| Academy-II-external.zip | 359,963 | `5735c643f5adcd703765ece2d5389b03ead856598b3ff25d89cee8c2ad6fde68` |

To check or regrade the delivered study without training, first compare
the hashes with the table, then extract. Use a short parent path on
Windows. Verify known artifacts **before** loading any trusted checkpoint.

```powershell
Get-FileHash -Algorithm SHA256 ..\Academy-II-runs.zip, ..\Academy-II-external.zip
Expand-Archive -LiteralPath ..\Academy-II-runs.zip -DestinationPath .\runs\academy-original
Expand-Archive -LiteralPath ..\Academy-II-external.zip -DestinationPath ..\Academy-II-external
$outside = (Resolve-Path ..\Academy-II-external).Path
& $py -m examples.check_academy_ii runs/academy-original
& $py -m examples.check_academy_ii $outside --external
& $py -m blackstar.academy_ii.report results/academy_ii/training.json "$outside\holdout" runs/academy-original/predictions "$outside\predictions" runs/academy-regraded
& $py -m blackstar.academy_ii.diagnostics "$outside\holdout" runs/academy-original/predictions "$outside\predictions" runs/academy-diagnostics.json
& $py -m blackstar.academy_ii.rounding runs/academy-rounding.json
```

The public check covers 63 pairs of checkpoint files at
`study/<method>-<seed>/{best,last}.pt` and 79 public prediction logs.
The external check covers the key, question file and 79 external logs.
The score report also validates both manifests, row order and all output
file hashes. Compare `scores_sha256` and `estimates_sha256` in each
`evaluation.json`. CSV and gzip container bytes can vary across platforms.
The fixed raw weight digest and the restart-file digest answer different
questions. The latter includes elapsed times and optimizer state.

## Repeat the full study

The original training archive is unnecessary. To match the external
sample use the released external archive above. If reproducing from the
key, regenerate the questions **in a sibling folder**. The authoring
program uses only the standard library, runs under Python isolation and
rejects destinations in Git. Only the training scripts read development
data during fitting. No blind file path is passed into the trainer.

```powershell
$root = (Get-Location).Path
$outside = (Resolve-Path ..\Academy-II-external).Path
$run = "runs/academy-repeat"
$sealed = Join-Path (Split-Path $root -Parent) "Academy-II-redrawn"
$private = Join-Path (Split-Path $root -Parent) "Academy-II-repeat-predictions"
Push-Location ..
try {
    & $py -I "$root\examples\academy_ii_blind.py" $sealed --seed-file "$outside\holdout\blind.seed"
} finally {
    Pop-Location
}
& $py -m blackstar.academy_ii.sweep "$run/study"
& $py -m blackstar.academy_ii.lock "$run/study" "$run/training.json"
& $py -m blackstar.academy_ii.evaluate "$run/study" "$run/training.json" $sealed "$run/predictions" $private
& $py -m blackstar.academy_ii.report "$run/training.json" $sealed "$run/predictions" $private "$run/evaluation"
& $py -m blackstar.academy_ii.reproduce --repeat $run --output "$run/comparison.json"
& $py -m blackstar.academy_ii.diagnostics $sealed "$run/predictions" $private "$run/diagnostics.json.gz" --records $run
& $py -m blackstar.academy_ii.rounding "$run/rounding.json" --lock "$run/training.json"
```

Each worker exits before the next starts. The sweep writes one restart
state per validation boundary, every 25 updates. After an interruption
with an intact `last.pt`, resume the sweep with
`& $py -m blackstar.academy_ii.sweep "$run/study" --resume`. This verifies
completed files and continues unfinished fits. If interrupted before the
first checkpoint, use a fresh output directory. No scoring command selects
a checkpoint. Keep at least 1 GB free for one run after installing Python
and its dependencies, plus room for separately extracted archives.

### Comparing restart states

If both original and repeated artifacts are available, check the original
archive first. Then compare the complete trusted local restart states.
The comparison excludes only `seconds` and `tokens_per_second` from each
training log.

```powershell
& $py -m examples.check_restarts runs/academy-original/study "$run/study" "$run/restart_check.json"
```

The [same-machine repeat](results/academy_ii/repeat.json) ran the entire
grid sequentially from a clean Git archive of `66aa087`. A separate
authoring process rebuilt the external sample from its key. The first
and second training locks differ because of timing data. All 63 paired
initializations, training histories, exposures, best and last tensor
digests, both least-squares fits, and all 158 prediction files matched.
The score and estimate digests matched. The 63 best files matched byte
for byte. No last file matched byte for byte. [Restart comparison](results/academy_ii/restart_check.json)
found no remaining differences in models, optimizers, schedulers, RNG
states or logs. Wall time was 646.09 s for the second sweep and 122.85 s
for inference and audits. No independent machine or implementation was
involved in that repeat.

## Fresh hidden instances without the external archive

The supplied records let anyone audit all aggregate results. For a new
draw, from the repository root after the environment setup, use the
following alternative to the original sample workflow. Record the new
commitment, source version, protocol and settings before fitting. Have a
second person retain the external directory to strengthen blinding.
The public prompts remain the historical regression population.

```powershell
$root = (Get-Location).Path
$run = "runs/academy-new"
$sealed = Join-Path (Split-Path $root -Parent) "Academy-II-new"
$private = Join-Path (Split-Path $root -Parent) "Academy-II-new-predictions"
Push-Location ..
try {
    & $py -I "$root\examples\academy_ii_blind.py" $sealed
} finally {
    Pop-Location
}
New-Item -ItemType Directory -Path $run
Copy-Item "$sealed\commitment.json" "$run/commitment.json"
& $py -m blackstar.academy_ii.sweep "$run/study"
& $py -m blackstar.academy_ii.lock "$run/study" "$run/training.json"
& $py -m blackstar.academy_ii.evaluate "$run/study" "$run/training.json" $sealed "$run/predictions" $private --commitment "$run/commitment.json"
& $py -m blackstar.academy_ii.report "$run/training.json" $sealed "$run/predictions" $private "$run/evaluation" --commitment "$run/commitment.json"
& $py -m blackstar.academy_ii.reproduce --reference $run
```

A repeat comparison deliberately refuses different blind commitments.
Sampling another key changes instances within the same support. It can
reuse mathematical groups from an earlier draw. New distributions and
unseen templates require a separate partition audit.
