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

PowerShell 7.4.19 on Linux parsed these examples and ran the public
recount and summary-file comparisons. Native Windows execution has
not been validated. Use NTFS and a short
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

## Rebuild the evidence without fitting models

[Results index](results/jepa/README.md) ·
[All paired results](results/jepa/CONFIRMATION.md)

These commands generate **new** files. The histories need a real
unshallowed Git checkout. Skip those two commands in an exported source
ZIP. All other checks in this section use only the public source. The
design checks call the original analytical and numerical references,
including SciPy. Use the same Python and solver versions to compare
compressed bytes. A failure of byte equality across platforms should
be investigated separately from the numerical values.

```bash
mkdir -p runs
python -S -m examples.audit_composition_commits
python -S -m examples.audit_jepa_commits
python -m examples.audit_jepa_groups --output runs/jepa-exclusions.json
cmp results/jepa/groups.json runs/jepa-exclusions.json
python -m examples.jepa_tables runs/jepa-confirmation.md
cmp results/jepa/CONFIRMATION.md runs/jepa-confirmation.md
for stage in pilot confirm; do
  python -m examples.jepa_tree_effects "$stage" "runs/jepa-$stage.json"
  cmp "results/jepa/trees/${stage}_templates.json" "runs/jepa-$stage.json"
done
for study in harmonic transfer trees; do
  python -m blackstar.jepa.design "$study" "runs/jepa-design/$study"
  diff -r "results/jepa/$study/design" "runs/jepa-design/$study"
done
```

```powershell
New-Item -ItemType Directory -Path runs -Force | Out-Null
function Assert-BlackStarMatch($expected, $actual) {
    if ((Get-FileHash $expected).Hash -ne (Get-FileHash $actual).Hash) {
        throw "File differs from $expected"
    }
}
Invoke-BlackStarPython -S -m examples.audit_composition_commits
Invoke-BlackStarPython -S -m examples.audit_jepa_commits
Invoke-BlackStarPython -m examples.audit_jepa_groups --output runs/jepa-exclusions.json
Assert-BlackStarMatch results/jepa/groups.json runs/jepa-exclusions.json
Invoke-BlackStarPython -m examples.jepa_tables runs/jepa-confirmation.md
Assert-BlackStarMatch results/jepa/CONFIRMATION.md runs/jepa-confirmation.md
foreach ($stage in "pilot", "confirm") {
    Invoke-BlackStarPython -m examples.jepa_tree_effects $stage "runs/jepa-$stage.json"
    Assert-BlackStarMatch "results/jepa/trees/$($stage)_templates.json" "runs/jepa-$stage.json"
}
foreach ($study in "harmonic", "transfer", "trees") {
    Invoke-BlackStarPython -m blackstar.jepa.design $study "runs/jepa-design/$study"
    foreach ($item in (Get-ChildItem "results/jepa/$study/design" -File)) {
        Assert-BlackStarMatch $item.FullName "runs/jepa-design/$study/$($item.Name)"
    }
}
```

## Check only the ordinary models

With the original 45 plain state dictionaries under `runs/jepa/deployed`,
run `python -m examples.check_jepa_backbones runs/jepa/deployed` or
`Invoke-BlackStarPython -m examples.check_jepa_backbones runs/jepa/deployed`
in the environment above. This works without the training archive.
The checker uses the [trusted digests](results/jepa/deployment.json)
from the project and ignores any manifest beside the supplied files.
It checks each file before loading, then verifies the state dictionary,
parameter count, decoded predictions and current codes. It reads only
the confirmation inputs from the frozen data. Expect 15 harmonic models
and 50 panels, 20 transfer models and 55 panels, 10 readers and 30 panels.
A matching prediction digest measures repeatability, even for a wrong
answer. Run the verifier only with trusted files on the original CPU
stack. A different serializer or numerical kernel can change a digest.

## Inspect a replay and remove the head

Once a strict full replay has completed, use its output directory for
these commands. The raw output payloads must match the first forecasts.
Alternatively replace `runs/jepa-repeat` with `runs/jepa/first` after
extracting the original archive. The prediction reader for the atlas
never loads a checkpoint. The export command reads trusted training
state and verifies every panel after stripping. The polar and
[frozen-encoder](JEPA_PHASE_AUDIT.md) calculations are exploratory.
The latter reads all 105 final harmonic checkpoints. Its digest of the
decoded record on the original CPU stack was
`727df2a49c7e383a04f2c08eb3101e0d2f828d3faeda7ec2a2f87a4121ec6b9d`.
The exact rank tests use the stored weights. Last-bit differences in
the inverse, condition estimates and trajectories can change this
digest with another linear algebra library.

```bash
python -m examples.export_jepa runs/jepa-repeat runs/jepa-export
python -m examples.check_jepa_backbones runs/jepa-export --output runs/jepa-plain.json
python -m examples.jepa_atlas runs/jepa-repeat runs/jepa-gallery
python -m examples.jepa_error_budget runs/jepa-repeat runs/jepa-polar.csv
cmp results/jepa/polar_exploratory.csv runs/jepa-polar.csv
python -m examples.jepa_phase_audit runs/jepa-repeat runs/jepa-phase.json.gz
```

```powershell
Invoke-BlackStarPython -m examples.export_jepa runs/jepa-repeat runs/jepa-export
Invoke-BlackStarPython -m examples.check_jepa_backbones runs/jepa-export --output runs/jepa-plain.json
Invoke-BlackStarPython -m examples.jepa_atlas runs/jepa-repeat runs/jepa-gallery
Invoke-BlackStarPython -m examples.jepa_error_budget runs/jepa-repeat runs/jepa-polar.csv
Assert-BlackStarMatch results/jepa/polar_exploratory.csv runs/jepa-polar.csv
Invoke-BlackStarPython -m examples.jepa_phase_audit runs/jepa-repeat runs/jepa-phase.json.gz
```

Open `runs/jepa-gallery/index.html` locally. The self-contained viewer
can select a system, seed, arm and example, display trajectories and
latent projections, and inspect the original prompt and attempted
derivative. The plots use the primary panel and the first trajectory
group for each setting. A plot is an illustration. Tables use all
groups. The `--subset` option restricts the build to static figures.

To check the secondary zero-update study, use the **first** raw archive
so the original checkpoint file hashes also match. The command
`python -m examples.transfer_jepa_probes runs/jepa/first runs/jepa-zero.json`
regenerates [the transfer record](results/jepa/transfer/zero_update.json).
On PowerShell replace `python` with `Invoke-BlackStarPython`.

### Load one exported COSMOS backbone

This example runs from the repository root with either a local export
or an extracted backbone archive. For the latter, set `root` to
`Path("runs/jepa/deployed/harmonic")`. Check the archive digest
separately before using any supplied weights. Use the project's trusted
manifest for the example below. It requires the original export bytes.

```python
from pathlib import Path

import torch

from blackstar.generalization.manifest import file_sha
from blackstar.generalization.train import digest_weights
from blackstar.geometry.records import read
from blackstar.jepa.harmonic import build
from blackstar.training import load

torch.set_num_threads(1)
root = Path("runs/jepa-export/harmonic")
name = "flow-joint-1011"
record = read(Path("results/jepa/deployment.json"))["harmonic"][name]
weights = root / (name + ".pt")
assert file_sha(weights) == record["deployment_file_sha256"]
spec = read(Path("configs/jepa_harmonic.json"))["systems"]["flow"]
core = build("flow", spec).double().eval()
core.load_state_dict(load(weights), strict=True)
assert digest_weights(core) == record["model_sha256"]
with torch.no_grad():
    x = torch.tensor([[0.75, 0.0, 1.21]], dtype=torch.float64)
    path = core(x, 0.1, 8)
assert path.shape == (1, 9, 3)
assert torch.isfinite(path).all()
```

The coordinates are Q,P,κ. Entry zero of this example is the decoded
reconstruction. Scoring uses the exact initial observation for
time-zero drift and evaluates reconstruction separately. Head-free
weights contain no optimizer or target. Resume using the full training
archive only.

### Machine and storage budget

The first complete set occupied about 926 MiB under `runs/`. Allow extra
space for a separate strict run and intermediate files. First fitting
peaked below 426 MiB. Analysis peaked below 635 MiB. These are Linux
process measurements, independent of system RAM and disk overhead.
The [stage table](results/jepa/overview/stages.csv) reports CPU seconds
and fit elapsed time separately. This study keeps the full grid outside
the CI job.

### Compare both archives

The [first wheel replay](results/jepa/wheel_replay.json) used an
isolated installation of the library, with the configs, examples and
results copied to a working directory outside the source tree.
[Validation metadata](results/jepa/validation.json) lists its source
commit and package digest. To audit both trusted archives on your CPU,
use the original at `runs/jepa/first` and a completed strict replay at
`runs/jepa-repeat`. The replay must contain both stages of every study.

```bash
python -m examples.audit_jepa_replay runs/jepa/first runs/jepa-repeat runs/jepa-state.json
```

```powershell
Invoke-BlackStarPython -m examples.audit_jepa_replay runs/jepa/first runs/jepa-repeat runs/jepa-state.json
```

The check reads one pair of saved states at a time, verifies their
file hashes against their own locked ledgers and compares tensor
bytes and all decoded fields except the three clock readings in the
last training log. It uses the repository's CPU weights-only loader.
The [first comparison](results/jepa/decoded_state.json) is a record
of a specific runtime. A different serializer may produce a different
number of byte-identical files even when the same values are recovered.
See the [deployment manifest](results/jepa/deployment.json) for
the original stripped weight and forecast digests.

### Diagnose differences across CPU kernels

This is an exploratory deployment check after scoring. The exact checker
above remains authoritative for a same-stack repeat. A separate
[diagnostic](examples/compare_jepa_outputs.py) measures differences
when the weight bytes agree but the prediction digest might differ.
It requires ordinary exported weights and the original prediction
archive or an exact replay. Only the final joint predictions are read,
after the corresponding model has run. Independent checks of the
weights and archived forecasts against the public digests are mandatory.

From the project root, use `python -m examples.compare_jepa_outputs runs/jepa/deployed runs/jepa/first runs/comparison.json`.
Substitute `Invoke-BlackStarPython` in PowerShell. A successful exit
means the measurements completed. Check each model's `exact` field.
There is no numerical acceptance threshold. If the digests disagree,
inspect the unequal scalar counts and largest absolute differences in
the raw codes, trajectories and diagnostics. For expressions, inspect
how many complete decoded records changed, including tags and text.

For the Linux experiment, run the comparison in three new processes
on one x86-64 host. Leave `ATEN_CPU_CAPABILITY` unset first. Then request
`avx2` and `default`, each with a new output name. Request only settings
supported by the machine. Record the reported PyTorch capability too.
All 45 joint models and every panel enter each comparison. This tests
PyTorch operator dispatch within one installation. Other libraries can
still choose different instructions independently. It cannot substitute
for running Windows or a different physical CPU.

### Check the installed library against a source ZIP

The [packaging record](results/jepa/packaging.json) identifies the
corrected build and two earlier failures. Its
[JEPA replay](results/jepa/packaging_replay.json) and
[parent replay](results/jepa/backward_replay.json) use the same
commands and CPU dependencies as the first runs.

An editable checkout can mask an installation problem. To isolate the
library, extract a **fresh** full project ZIP elsewhere and use its root
as the working directory. Keep the pinned dependencies from the environment
above. Use a fresh shell or subshell, a new wheel directory and a new
sibling installation directory. These commands exercise the archive
boundary with the wheel first on the import path and the ZIP second.
The archive tests use temporary dummy files. The installed package
must refuse blind inputs and outputs under an exported Black Star study
even when the source tree has no Git metadata.

```bash
(
    set -eu
    test ! -e ../blackstar-installed
    python -m pip wheel --no-deps . -w runs/zip-wheel
    python -m pip install --no-deps --no-index --target ../blackstar-installed runs/zip-wheel/*.whl
    export PYTHONSAFEPATH=1
    export PYTHONPATH="$(cd ../blackstar-installed && pwd):$PWD"
    python -c "import blackstar, pathlib; assert pathlib.Path(blackstar.__file__).resolve().is_relative_to(pathlib.Path('../blackstar-installed').resolve())"
    python -m pytest -q --import-mode=importlib
)
```

For PowerShell keep the `Invoke-BlackStarPython` function and
`$python` pointing to the pinned environment. Use a fresh destination.

```powershell
if (Test-Path ../blackstar-installed) { throw "Choose a fresh installation directory" }
Invoke-BlackStarPython -m pip wheel --no-deps . -w runs/zip-wheel
$wheel = (Get-Item runs/zip-wheel/*.whl).FullName
Invoke-BlackStarPython -m pip install --no-deps --no-index --target ../blackstar-installed $wheel
$oldSearch = $env:PYTHONPATH
$oldSafe = $env:PYTHONSAFEPATH
try {
    $env:PYTHONSAFEPATH = "1"
    $env:PYTHONPATH = (Resolve-Path ../blackstar-installed).Path + [IO.Path]::PathSeparator + (Get-Location).Path
    Invoke-BlackStarPython -c "import blackstar, pathlib; assert pathlib.Path(blackstar.__file__).resolve().is_relative_to(pathlib.Path('../blackstar-installed').resolve())"
    Invoke-BlackStarPython -m pytest -q --import-mode=importlib
} finally {
    $env:PYTHONPATH = $oldSearch
    $env:PYTHONSAFEPATH = $oldSafe
}
```
