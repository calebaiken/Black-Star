# Reproducing Black Star’s auxiliary prediction experiments

Use the repository root of `research/jepa-auxiliary`. The library and
existing CLI ship in the wheel. Scripts, frozen records and configs
ship in the source checkout. The [protocol](JEPA_PROTOCOL.md) specifies
the hypotheses and evidence gates. The [architecture](JEPA_ARCHITECTURE.md)
gives an opt-in training example. None of these commands modifies a
previous research record. Use a fresh output path for a new run.

## Environment

Use a short local path and a filesystem with hard links for atomic record
publication. Run one process at a time. No GPU, TensorFlow, paid service
or external data is required. These pins describe the original Linux
CPU environment. Use a clean Python 3.12 environment and record any
changed versions if a platform lacks one of the listed wheels.

### Linux, Bash

```bash
set -eu
python3.12 -m venv .venv
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=314159
python -m pip install 'torch==2.16.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,research]' numpy==2.5.5 scipy==1.17.0 sympy==1.14.0 jsonschema==4.26.0 pytest==9.2.0 ruff==0.17.8
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

### Windows 11, PowerShell

Native Windows execution has not been validated. Use NTFS and a short
checkout name such as `C:\bs`. These commands invoke the virtual
environment's interpreter directly without a script execution policy change.

```powershell
$ErrorActionPreference = "Stop"
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Cannot create environment" }
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:PYTHONHASHSEED = "314159"
function Invoke-BlackStarPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Python exit code $LASTEXITCODE" }
}
Invoke-BlackStarPython -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
Invoke-BlackStarPython -m pip install -e ".[dev,research]" numpy==2.5.5 scipy==1.17.0 sympy==1.14.0 jsonschema==4.26.0 pytest==9.2.0 ruff==0.17.8
Invoke-BlackStarPython -m pip check
Invoke-BlackStarPython -m ruff check .
Invoke-BlackStarPython -m ruff format --check .
Invoke-BlackStarPython -m pytest -q
```

## Recount public evidence and run smoke cases

The first check requires only NumPy and the source records. It verifies
commitments, schedules, paired intervals, group counts and coverage.
The next command rebuilds compact tables. The smoke command deliberately
interrupts first-seed fits and restarts from saved training state. It uses
separate examples, a short schedule and the complete analysis pipeline.
Its accuracy has no inferential value.

```bash
python -m examples.review_jepa
python -m examples.summarize_jepa runs/jepa-tables
diff -r results/jepa/overview runs/jepa-tables
python -m examples.replay_jepa runs/jepa-smoke --exercise-restart
```

```powershell
Invoke-BlackStarPython -m examples.review_jepa
Invoke-BlackStarPython -m examples.summarize_jepa runs/jepa-tables
foreach ($item in (Get-ChildItem results/jepa/overview -File)) {
    $actual = Get-FileHash (Join-Path "runs/jepa-tables" $item.Name)
    if ($actual.Hash -ne (Get-FileHash $item.FullName).Hash) { throw $item.Name }
}
Invoke-BlackStarPython -m examples.replay_jepa runs/jepa-smoke --exercise-restart
```

## Full fit, interrupted recovery and same-stack comparison

Use `--study harmonic` to restrict the grid. Stage names are `smoke`
(default), `pilot`, `confirm` and `both`. Paired confirmation always uses
the original published weight choice and CPU prefixes. Local hardware
speed does not select new checkpoints. The opt-in `--strict` check
compares the original hashes of tensor, optimizer and RNG state,
histories, raw predictions, measurements, intervals and per-seed tables.
Different kernels, CPU architecture, software or serialization can change
exact results. Report mismatches before interpreting any such replay.

```bash
python -m examples.replay_jepa runs/jepa-repeat --stage both --strict --exercise-restart
```

```powershell
Invoke-BlackStarPython -m examples.replay_jepa runs/jepa-repeat --stage both --strict --exercise-restart
```

If interrupted, invoke the **same command with `--resume` appended**.
The plan binds the stages, design and selection, and checked predictions
resume at job boundaries. The same program refuses to reuse a completed
directory. The default smoke invocation is the only grid needed for a
quick check. Full fitting is excluded from routine CI.

With output `runs/jepa-repeat`, each study stores training under
`<study>/<stage>/<system>-<arm>-<seed>/`. The last checkpoint stores
optimizer, scheduler, Python and Torch RNGs, online model, optional
predictor and target, and the full history. Prefix checkpoints are
`step_N.pt`. Validation-best weights are kept for audit. Inspect
`<study>/sealed/<stage>/` for the lock, digests and evaluation, and
`<study>/predictions-<stage>/` for the raw outputs. The root
`complete.json` appears only on completion. Load trusted files only.

### Expose the training and inference boundary

For one smoke study the following commands use fresh directories.
On PowerShell use `Invoke-BlackStarPython` instead of `python`.

```bash
python -m blackstar.jepa.training harmonic smoke runs/check/fit
python -m blackstar.jepa.training harmonic smoke runs/check/fit --seal runs/check/lock
python -m blackstar.jepa.score harmonic smoke runs/check/fit runs/check/lock runs/check/raw
python -m blackstar.jepa.score harmonic smoke runs/check/fit runs/check/lock runs/check/raw --analyze runs/check/eval
python -m blackstar.jepa.design harmonic runs/check/design
diff -r results/jepa/harmonic/design runs/check/design
```

The first scoring command has access to test inputs only through the
registered reader. The second verifies all raw hashes before reading
labels. It can run the target encoder to measure prediction errors
and train-only probes. It cannot edit the prediction files. Training
does not require the earlier weights. Do not use generated local
design files as substitutes for frozen publication inputs.

## Optional source archives

With the **original** JEPA archive extracted into an empty location at
`runs/jepa/first`, run `python -m examples.review_jepa --archive runs/jepa/first`.
This also checks raw checkpoint bytes and regrades predictions without
loading a network. Repeated fits have different resource and file digests.
Keep them in separate directories.

[PR #6 reproduction](COMPOSITION_REPRODUCTION.md) describes the parent
record. With the original composition archive, run
`python -m examples.audit_jepa_baseline runs/composition`.
The same command accepts a strict parent replay directory.
With the trusted original geometry and composition archives installed
under `runs/`, use `python -m examples.check_jepa_compatibility runs`.
The second audit checks original file hashes before restoring weights.
For PowerShell substitute `Invoke-BlackStarPython` in each command.
