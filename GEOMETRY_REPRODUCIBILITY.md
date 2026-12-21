# Reproducing geometric reasoning on CPU

Use a fresh checkout of `research/geometric-reasoning`. The installed wheel
contains `blackstar.geometry`. The generators, frozen data, example commands
and published tables require the source tree. Run from its root on a local
filesystem with hard links (for example NTFS or ext4). Use a short path on
Windows. Keep output under a **new** `runs/` directory. Do not point a
training or scoring command at a published measurement folder.

## Quick integrity check

No third-party packages, checkpoints or model imports are needed for this
read-only check. It recalculates split exclusions, update budgets, paired
seed differences and the CPU-prefix rule. Use `python3.12` in place of
`py -3.12` on Linux.

```powershell
py -3.12 -S -m examples.review_geometry
if ($LASTEXITCODE -ne 0) { throw "Geometry recount failed" }
```

## Environment

Measured on Linux x86-64. PowerShell examples assume a Windows Python 3.12
launcher and an NTFS checkout. Windows runtime and memory were not measured.
Each code block continues in the same PowerShell session. The research
extra adds SciPy for independent checks. Neither CUDA nor TensorFlow is used.

```powershell
$ErrorActionPreference = "Stop"
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Environment creation failed" }
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
function Invoke-GeometryPython {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with $LASTEXITCODE" }
}
Invoke-GeometryPython -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
Invoke-GeometryPython -m pip install -e ".[dev,research]" "numpy==2.5.5" "scipy==1.17.0" "sympy==1.14.0" "jsonschema==4.26.0" "pytest==9.2.0" "ruff==0.17.8"
Invoke-GeometryPython -m pip check
Invoke-GeometryPython -m ruff check .
Invoke-GeometryPython -m ruff format --check .
Invoke-GeometryPython -m pytest -q
```

In Bash use `python3.12 -m venv .venv`, activate with
`source .venv/bin/activate`, export the three thread settings above and
replace `Invoke-GeometryPython` with `python`. Paths use forward slashes.
Pin the packages as above for the closest comparison. PyTorch training
uses a single thread, deterministic algorithms and a seed for initialization.
Repeatability across platforms and software versions is unproven.

## Rebuild and smoke

Define a fresh root once. All output paths in subsequent blocks are relative
to this root. Dataset regeneration must reproduce the canonical content
hashes. The gzip wrapper can differ between Python versions. The tests compare
the decompressed data. Training and scoring always use the committed banks.

```powershell
$root = "runs/geometry-repeat"
if (Test-Path $root) { throw "Choose a new output directory" }
Invoke-GeometryPython -m blackstar.geometry.design "$root/design"
Invoke-GeometryPython -m examples.geometry_checks "$root/fixtures.json"
Invoke-GeometryPython -m blackstar.geometry.train "$root/smoke" --stage smoke
Invoke-GeometryPython -m blackstar.geometry.lock "$root/smoke" "$root/lock-smoke"
Invoke-GeometryPython -m blackstar.geometry.score "$root/smoke" "$root/lock-smoke" "$root/score-smoke"
Invoke-GeometryPython -m blackstar.geometry.analysis "$root/score-smoke" "$root/lock-smoke" "$root/tables-smoke"
```

The first training command alone makes a fast three-update check of all
35 combinations in a single interpreter. It reloads validation weights.
The complete smoke also audits all 105 checkpoints, reruns the reference
integrations and exercises every table. Smoke estimates have no uncertainty
intervals or scientific interpretation. Use a new root after an interrupted
smoke run.

## Training and evaluation

The pilot runs 105 fits in fresh sequential processes. The lock independently
validates every weight file, exposure, optimizer step and paired start before
export. It also produces a CPU budget from pilot timings. The confirmation
uses the **published** pilot budget in `results/geometry/pilot/budget.json`
so that every repeat evaluates the same prefixes. Recomputed local timings
are descriptive. Keep the freshly generated pilot lock for scoring that
pilot. Never substitute different test data or checkpoints into an old lock.

```powershell
Invoke-GeometryPython -m blackstar.geometry.train "$root/pilot" --stage pilot
Invoke-GeometryPython -m blackstar.geometry.lock "$root/pilot" "$root/lock-pilot"
Invoke-GeometryPython -m blackstar.geometry.train "$root/confirm" --stage confirm
Invoke-GeometryPython -m blackstar.geometry.lock "$root/confirm" "$root/lock-confirm"
```

The following commands require completed matching locks. The checks on
entry verify all recorded checkpoint file hashes before loading test
descriptors. No gradient update occurs inside scoring. Each new set of
scores has its own table directory.

```powershell
foreach ($stage in "pilot","confirm") {
    Invoke-GeometryPython -m blackstar.geometry.score "$root/$stage" "$root/lock-$stage" "$root/score-$stage"
    Invoke-GeometryPython -m blackstar.geometry.analysis "$root/score-$stage" "$root/lock-$stage" "$root/tables-$stage"
}
```

### Interruption and restoration

Resume a partial full-stage training sweep with the same root, stage,
source and package versions. For example, after an interrupted confirmation
use the following **instead of** rerunning its training line.

```powershell
Invoke-GeometryPython -m blackstar.geometry.train "$root/confirm" --stage confirm --resume
```

Completed cells are skipped only after checking their file hashes. The
active cell restarts from `last.pt` with the model, AdamW, schedule, RNG,
batch position and timing log. Interrupted work since the last checkpoint
is replayed. Before the first complete checkpoint, recognized fragments
are preserved in an adjacent `.interrupted-…` directory. A finished stage
refuses a second invocation. A completed best file is for diagnostics only.
For local inspection of trusted weights, use `blackstar.geometry.train.restore`.

The scorer also accepts `--resume` for an incomplete score directory.
It verifies completed per-system records and saved trajectories, then
restarts any unfinished system. Interrupted exports from `lock` or
`analysis` should use a fresh destination. These commands do not refit.
Do not load checkpoints of unknown provenance.

## Optional in-process replay

For a shorter run on a laptop, the following driver uses the same task
and optimizer but reuses the interpreter. It still performs all 300
updates per fit in sequence. This changes the meaning of peak memory.
Every row shares the process high-water mark so far. Keep the main
multi-process records for comparing model memory. The replay holds the
published CPU prefix fixed. It adds no independent replicates.

The first seed of each stage is deliberately stopped at update 173 and
reloaded in this example. Omit `--exercise-resume` to run straight through.
If interrupted, repeat the same training command with `--resume` appended,
keeping the original exercise setting. The lock checks can take time
because every checkpoint is reopened.

```powershell
$repeat = "runs/geometry-replay"
if (Test-Path $repeat) { throw "Choose a new replay directory" }
foreach ($stage in "pilot","confirm") {
    Invoke-GeometryPython -m examples.replay_geometry "$repeat" $stage --exercise-resume
    Invoke-GeometryPython -m blackstar.geometry.lock "$repeat/$stage" "$repeat/lock-$stage"
    Invoke-GeometryPython -m blackstar.geometry.score "$repeat/$stage" "$repeat/lock-$stage" "$repeat/score-$stage"
    Invoke-GeometryPython -m blackstar.geometry.analysis "$repeat/score-$stage" "$repeat/lock-$stage" "$repeat/tables-$stage"
}
```

## Check released raw data

Keep the optional raw archive and its contents outside the checkout. It
contains the original two sets of weights and the predicted states.
Only use trusted downloads. Verify the archive against the supplied
checksums before extracting. The archive
`Black-Star-Geometry-runs.zip` has 441,110,837 bytes. Its SHA-256 is
`96973c5167f40f27742ec6e5b8b8a8703feff9331bcca823174e3a9b19f4f4b1`.
It contains 1,260 checkpoints, 12 trajectory archives, 560 fit and history
files and four plan and completion records. On PowerShell, place the ZIP
next to the source folder, then from the source root use
`Get-FileHash ../Black-Star-Geometry-runs.zip -Algorithm SHA256` followed
after verification by
`Expand-Archive ../Black-Star-Geometry-runs.zip ../Black-Star-Geometry-runs`.
Use an empty destination. The following example expects the extracted
folder to contain `pilot`, `confirm`, `score-pilot` and `score-confirm`.
The standard-library command reads the bytes without deserializing weights.
The second checker reads archived trajectories with PyTorch's restricted
tensor loader. It recomputes state, phase and invariant diagnostics with
a separate NumPy implementation and checks the paired bootstrap intervals.
These audits add no new model fits. Use the original releases here because
timing information changes the checkpoint hashes of a new run.

```powershell
$archive = "../Black-Star-Geometry-runs"
Invoke-GeometryPython -S -m examples.review_geometry --archive "$archive"
foreach ($stage in "pilot","confirm") {
    Invoke-GeometryPython -m examples.check_geometry_paths "$archive" $stage "$root/recount-$stage.json"
    Invoke-GeometryPython -m examples.audit_action_speed "$archive" $stage "$root/speed-$stage.json"
    Invoke-GeometryPython -m examples.audit_duffing_escape "$archive" $stage "$root/escape-$stage.json"
}
```

The last two commands rerun the exploratory checks on angular speeds and
Duffing escape. The second uses rational interval bounds on the loaded
binary64 coefficients and an independent learned-ODE integration. Verify
the expected initial data, potential hashes and lower bounds against the
[additional audit records](results/geometry/README.md#recount-and-repeat).
Different numerical libraries may produce small differences in the
adaptive solver.

To compare a completed in-process replay with the original archives, run
the comparison on the original and repeat directories. It reports differing
file bytes independently of tensor and scientific mismatches.

```powershell
foreach ($stage in "pilot","confirm") {
    Invoke-GeometryPython -m examples.replay_geometry "$repeat" $stage --compare "$archive" --output "$root/restart-$stage.json"
}
```

## What to expect

The [published repeat](GEOMETRIC_DYNAMICS_REPORT.md#numerical-checks-and-replication)
used a clean Git archive at `21300130b499693454c6040f025182e49b334110` for
the training, locking, scoring and tabulation commands. It used the later
checkout containing the original results for comparison. The current
branch contains all the required files. The comparison requires the
original checkpoint archive. With the source tree alone, compare every
repeated `tables-<stage>/analysis.json` field named `scores_sha256` to
`results/geometry/<stage>/evaluation/analysis.json`. Timing-dependent
lock hashes are expected to differ.

On the measured Linux host the two sweeps took 441 and 721 seconds,
including fresh interpreter startup for each fit. The single-interpreter
repeats took 110 and 204 seconds. Add roughly four minutes for scoring,
plus locking, analysis and environment setup. The original training peak
was under 315 MiB per worker. Scoring peaked below 455 MiB. Allow several
GiB of free space for dependencies, the archive and two sets of repeat
outputs. Hardware and package versions affect runtime. Windows has
different process accounting and has not been benchmarked.

## Rescoring the archived weights

To reproduce the [post-evaluation comparison](results/geometry/validation.json)
without retraining, use the original lock directories as read-only inputs.
Use the same environment as above. The script expects the extracted
archive in `$archive` and a working `$root`. It checks the trajectory
digest, the five CSVs and the reference file per stage. A different CPU
or numerical library may change the output. If so, keep the new output
and compare the discrepant columns before interpreting the difference.

```powershell
$validation = Get-Content -Raw results/geometry/validation.json | ConvertFrom-Json
foreach ($stage in "pilot","confirm") {
    $saved = "results/geometry/$stage"
    $score = "$root/archived-score-$stage"
    $tables = "$root/archived-tables-$stage"
    Invoke-GeometryPython -m blackstar.geometry.score "$archive/$stage" $saved $score
    Invoke-GeometryPython -m blackstar.geometry.analysis $score $saved $tables
    $expected = $validation.post_score_scope_checks.stages.$stage
    $result = Get-Content -Raw "$tables/analysis.json" | ConvertFrom-Json
    if ($expected.scores_sha256 -ne $result.scores_sha256) { throw "Scores changed for $stage" }
    foreach ($file in "estimates.csv","per_seed.csv","contrasts.csv","symmetry.csv","controls.csv","reference.json") {
        $digest = (Get-FileHash -LiteralPath "$tables/$file" -Algorithm SHA256).Hash
        if ($expected.$file -ne $digest) { throw "Difference in $stage $file" }
    }
    Write-Output "Original records matched for $stage"
}
```
