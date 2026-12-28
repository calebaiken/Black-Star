# Reproduce the Academy II follow-up

Run these PowerShell blocks from the study checkout. The
[preregistration](ACADEMY_FOLLOWUP_PROTOCOL.md) defines the comparisons.
The [secondary checks](results/academy_ii_followup/supplement.md)
explain the token and numerical diagnostics. Use fresh paths throughout.
A repeat should never write to `results/`.

## Choose a path

| Goal | What you need |
| --- | --- |
| Check the schedules, recorded scores and integer bounds | The checkout and Python 3.12 |
| Recount primary effects and token positions | Also the external ZIP, still no third-party packages |
| Regrade the first predictions | Also the external ZIP with both panels and prediction logs |
| Restore the original weights | The runs ZIP and the checkout |
| Repeat all 210 fits and score them | The checkout and two released keys in the external ZIP |
| Run on genuinely new samples | The checkout, two new externally generated commitments and a new protocol |

The experiments used one CPU thread on Linux x86-64. The command checks
used PowerShell 7.4.19 on Linux with an existing Python 3.12 environment.
Windows setup, speed and peak memory are unmeasured. Use a short checkout
path on Windows. Keep the external archive in a sibling directory outside
**every** Git checkout.
The released samples are regression cases for anyone who has seen them.
The Python package includes the study modules. The config, frozen banks,
commands in `examples/` and evidence require the checkout.

## Verify with Python alone

This short path is self-contained. Start inside `Black-Star`. The first
command checks the 180 decoder records, both panel digests and the four
CSV files. It independently verifies all 43,200 decrement bounds using
integer arithmetic on the saved weights. It never loads a checkpoint.
On Linux use `python3.12` in place of `py -3.12`.

```powershell
py -3.12 -S -m examples.review_academy_followup
if ($LASTEXITCODE -ne 0) { throw "Compact check failed" }
```

To include the individual predictions, put the smaller external ZIP
beside `Black-Star` and use this block. The check recounts the three
primary paired differences, reconstructs the 277,480 field predictions
from token assignments and checks the distinct layouts. It also compares
186,840 literal decoder outputs to their labels and calculates the expected
matches after reassignment. The full scorer below also accepts algebraically
equivalent responses.

```powershell
$ErrorActionPreference = "Stop"
$dataZip = "..\Academy-II-followup-external.zip"
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $dataZip).Hash -ne "92f181b62aae53ba7f6a33acddc359a540e965bc73c7036c126f13416e74630a") {
    throw "External archive checksum mismatch"
}
Expand-Archive -LiteralPath $dataZip -DestinationPath ..\review-external
py -3.12 -S -m examples.review_academy_followup --external ../review-external
if ($LASTEXITCODE -ne 0) { throw "Prediction check failed" }
```

The expected effects in percentage points are −6.02, +100.00, +6.67
on A and −7.60, +100.00, +6.67 on B. They compare strict against
shuffled, digits against varied and crossed against original. The
arithmetic bounds resolve 23,109 correct and 20,091 incorrect decisions.
The exploratory check of the irrelevant coefficient finds 5,117 changed
exponents for the original arithmetic units and 4,339 for the crossed
units, each out of 10,800 pairs. To regenerate the four secondary
audits in a new directory, use the following optional commands.

```powershell
New-Item -ItemType Directory -Path runs/secondary-review
py -3.12 -S -m examples.audit_academy_order runs/secondary-review/order_audit.json
if ($LASTEXITCODE -ne 0) { throw "Order audit failed" }
py -3.12 -S -m examples.audit_academy_arithmetic runs/secondary-review/arithmetic_audit.json
if ($LASTEXITCODE -ne 0) { throw "Arithmetic audit failed" }
py -3.12 -S -m examples.audit_academy_patterns ../review-external runs/secondary-review/pattern_audit.json
if ($LASTEXITCODE -ne 0) { throw "Layout audit failed" }
py -3.12 -S -m examples.audit_academy_answers ../review-external runs/secondary-review/answer_audit.csv
if ($LASTEXITCODE -ne 0) { throw "Answer audit failed" }
foreach ($name in "order_audit.json","arithmetic_audit.json","pattern_audit.json","answer_audit.csv") {
    if ((Get-FileHash "runs/secondary-review/$name").Hash -ne (Get-FileHash "results/academy_ii_followup/$name").Hash) {
        throw "Review output differs in $name"
    }
}
```

## Install and check the compact evidence

Start in a parent directory. Skip the clone when using the source ZIP.
Run the blocks in the same PowerShell session.

```powershell
git clone --single-branch --branch research/academy-ii-followup https://github.com/calebaiken/Black-Star.git Black-Star
Set-Location .\Black-Star
$ErrorActionPreference = "Stop"
$repo = (Get-Location).Path
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
function Invoke-BlackStarStudyPython {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with $LASTEXITCODE" }
}
Invoke-BlackStarStudyPython -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
Invoke-BlackStarStudyPython -m pip install -e ".[dev,research]" "numpy==2.5.5" "scipy==1.17.0" "sympy==1.14.0" "jsonschema==4.26.0" "pytest==9.2.0" "ruff==0.17.8"
Invoke-BlackStarStudyPython -m pip check
$mod = "blackstar.academy_ii.followup"
$records = (Resolve-Path .\results\academy_ii_followup).Path
Invoke-BlackStarStudyPython -m "$mod.evidence"
Invoke-BlackStarStudyPython -m ruff check .
Invoke-BlackStarStudyPython -m ruff format --check .
Invoke-BlackStarStudyPython -m pytest -q
```

The verifier reads both committed score archives. It checks training
settings, seed order, group counts, integer contingency tables, reader
coverage, conditional contrasts and score digests. It does not need to
deserialize a model or regenerate any question.

## Check the two optional archives

Place `Academy-II-followup-runs.zip` and `Academy-II-followup-external.zip`
next to the checkout. Check their SHA-256 hashes against the delivered
checksums before extraction. Run just the commands for the archives you
need. The runs ZIP contains `study/<method>-<seed>/`. The external ZIP
contains `A/`, `B/`, `logs-A/` and `logs-B/`.

| Archive | Files | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `Academy-II-followup-runs.zip` | 842 | 1,992,638,827 | `8c82cd409d4d8b5d6a11069605753994eeffb12a181a2ac5ab9c94e4ffa3cd9d` |
| `Academy-II-followup-external.zip` | 438 | 11,886,714 | `92f181b62aae53ba7f6a33acddc359a540e965bc73c7036c126f13416e74630a` |

Extracted sizes are about 2.03 GiB and 44 MiB. Only the smaller archive
is needed for the recount, regrading and exploratory checks. The external
archive includes the previously held-out questions, labels and keys.

```powershell
$weightsZip = "..\Academy-II-followup-runs.zip"
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $weightsZip).Hash -ne "8c82cd409d4d8b5d6a11069605753994eeffb12a181a2ac5ab9c94e4ffa3cd9d") {
    throw "Checkpoint archive checksum mismatch"
}
Expand-Archive -LiteralPath $weightsZip -DestinationPath .\runs\followup-original
Invoke-BlackStarStudyPython -m examples.check_academy_followup runs/followup-original

$externalZip = "..\Academy-II-followup-external.zip"
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $externalZip).Hash -ne "92f181b62aae53ba7f6a33acddc359a540e965bc73c7036c126f13416e74630a") {
    throw "External archive checksum mismatch"
}
Expand-Archive -LiteralPath $externalZip -DestinationPath ..\followup-external
$external = (Resolve-Path ..\followup-external).Path
Invoke-BlackStarStudyPython -m examples.check_academy_followup $external --external
Invoke-BlackStarStudyPython -S -m examples.review_academy_followup --external $external
Invoke-BlackStarStudyPython -m examples.check_academy_intervals $external
```

The byte checks cover 420 checkpoints and 434 key, question and
prediction files. The standard-library recount independently identifies
the central inputs, compares copied fields and uses integer long division
for ties-to-even rounding. It also recounts literal decoder answers.
The [interval check](examples/check_academy_intervals.py) requires NumPy.
It reconstructs the cluster multiplicities from the original prompts
using the registered random stream. It checks 230 estimates and
contrasts, including the order-by-rate and offset interactions, by
counting in integers and interpolating sorted ranks. This comparison
applies to the original panels where every direct success was literal.
The scoring commands also check metadata. Loading a model requires
a trusted local file. For example, inspect the original
fixed-budget Small model after completing the runs check.

```powershell
Invoke-BlackStarStudyPython -c "from blackstar.academy_ii.followup.train import restore; m,log = restore('runs/followup-original/study/small_strict_flat-7/last.pt'); print(log['step'], log['meta']['parameters'])"
```

## Regrade without training

The numerical units are reconstructed from eight parameters apiece in
the lock. The saved direct responses, copied fields, original token roles
and raw numeric outputs are checked and scored. A difference in the
numerical forward pass halts regrading. Use the standard-library recount
to check the archived decisions on hardware with different kernels.
This path needs only the external archive and Git records.

```powershell
$repeat = Join-Path $repo "runs\followup-regraded"
New-Item -ItemType Directory -Path $repeat
Copy-Item -LiteralPath "$records\training_audit.json","$records\training.json.gz" -Destination $repeat
Invoke-BlackStarStudyPython -m "$mod.score" $repeat $external A "$external/logs-A" "$repeat/A"
Invoke-BlackStarStudyPython -m "$mod.score" $repeat $external B "$external/logs-B" "$repeat/B" --first "$repeat/A"
Invoke-BlackStarStudyPython -m "$mod.evidence" --records $repeat --export "$repeat/tables"
Invoke-BlackStarStudyPython -m "$mod.diagnostics" $repeat $external "$repeat/diagnostics.json.gz"
Invoke-BlackStarStudyPython -m "$mod.sensitivity" $external "$repeat/sensitivity.json" --records $repeat --trace "$repeat/precision_trace.json"
foreach ($panel in "A","B") {
    $first = Get-Content -Raw "$records\$panel\summary.json" | ConvertFrom-Json
    $again = Get-Content -Raw "$repeat\$panel\summary.json" | ConvertFrom-Json
    if ($first.scores_sha256 -ne $again.scores_sha256) { throw "Different score content in $panel" }
}
```

## Run a new sweep

The seed banks are committed. The design command independently rebuilds
them in a fresh directory. The tests include two dummy panels, intentional
leakage and known synthetic effects. The smoke run makes three updates
and restores both checkpoint types. Review `peak_process_bytes` and
`elapsed_with_reload` before starting the sweep.

The [full repeat](results/academy_ii_followup/refit/comparison.json)
used `b4fbecf` for training and scoring, then the current branch for
comparison. The commands below run all stages from this branch. Its
training, inference and primary scoring code is identical to that export.
The environment variable sets Python's hash seed for the repeat. The
model and schedule seeds remain 7–11.

```powershell
$env:PYTHONHASHSEED = "314159"
$run = Join-Path $repo "runs\followup-new"
Invoke-BlackStarStudyPython -m pytest -q tests/test_academy_followup_data.py
Invoke-BlackStarStudyPython -m "$mod.design" "$run/design"
Invoke-BlackStarStudyPython -m "$mod.train" "$run/smoke" --method small_shuffle_flat --seed 7 --smoke
Get-Content "$run\smoke\fit.json"
Invoke-BlackStarStudyPython -m "$mod.train" "$run/study" --sweep
Invoke-BlackStarStudyPython -m "$mod.lock" "$run/study" "$run/locked"
```

Every fit runs sequentially in a fresh process. To continue an interrupted
sweep use the same command with `--sweep --resume`. The current fit needs
a saved `last.pt`. Configuration, step budget, batch order and completed
files are checked. Preserve partial runs if the first validation was
never reached. The lock refuses an incomplete study.

Regenerate the same two samples using the original keys in the external
archive. Run the author with Python isolation outside Git. Take the
external directory from the archive-check block.

```powershell
$parent = Split-Path -Parent $repo
$fresh = Join-Path $parent "followup-redrawn"
New-Item -ItemType Directory -Path $fresh
Push-Location $fresh
try {
    foreach ($panel in "A","B") {
        Invoke-BlackStarStudyPython -I "$repo/examples/academy_followup_holdouts.py" $panel $panel --key-file "$external/$panel/panel.seed"
    }
} finally {
    Pop-Location
}
```

Predict and score A before accessing B. The B commands require preserved
A results from the same model lock. This block assumes the new sweep
has finished. To skip training and reuse the archived models, go directly
to [the prediction check](#check-predictions-from-the-original-weights).

```powershell
$study = Join-Path $run "study"
$locked = Join-Path $run "locked"
Invoke-BlackStarStudyPython -m "$mod.inference" $study $locked $fresh A "$fresh/logs-A"
Invoke-BlackStarStudyPython -m "$mod.score" $locked $fresh A "$fresh/logs-A" "$locked/A"
Invoke-BlackStarStudyPython -m "$mod.inference" $study $locked $fresh B "$fresh/logs-B" --first "$locked/A"
Invoke-BlackStarStudyPython -m "$mod.score" $locked $fresh B "$fresh/logs-B" "$locked/B" --first "$locked/A"
Invoke-BlackStarStudyPython -m "$mod.diagnostics" $locked $fresh "$locked/diagnostics.json.gz"
Invoke-BlackStarStudyPython -m "$mod.evidence" --records $locked --export "$locked/tables"
Invoke-BlackStarStudyPython -m "$mod.repeat" $locked "$run/comparison.json" --compare-sweep
```

The last command compares the two training runs. It reports changes
in tensors, histories, raw logs, scores, diagnostics and paired estimates.
An identical training lock is rejected here. For a run with **restored**
weights use `--compare-logs` as shown below. If you also downloaded and
checked the original weights, compare all 210 optimizer and RNG states.

```powershell
Invoke-BlackStarStudyPython -m examples.check_restarts runs/followup-original/study $study "$run/restart-comparison.json"
```

In the [recorded repeat](results/academy_ii_followup/refit/restart_check.json)
all model tensors, optimizer and scheduler states, RNG states and
non-timing log fields matched. Expect different bytes in `last.pt`
because it includes timing data. See [the report](ACADEMY_FOLLOWUP_REPORT.md#clean-repeat-of-the-entire-study)
for the exact results on Linux.

## Check predictions from the original weights

To repeat only inference and scoring on the original models, use the
redrawn question directory above and two new output folders. Preserve
the original model lock. After making the fresh predictions and scores,
compare the raw file digests, group estimates and paired effects.

```powershell
$verify = Join-Path $repo "runs\followup-prediction-check"
$original = (Resolve-Path runs/followup-original/study).Path
New-Item -ItemType Directory -Path $verify
Copy-Item -LiteralPath "$records\training_audit.json","$records\training.json.gz" -Destination $verify
Invoke-BlackStarStudyPython -m "$mod.inference" $original $verify $fresh A "$fresh/verify-A"
Invoke-BlackStarStudyPython -m "$mod.score" $verify $fresh A "$fresh/verify-A" "$verify/A"
Invoke-BlackStarStudyPython -m "$mod.inference" $original $verify $fresh B "$fresh/verify-B" --first "$verify/A"
Invoke-BlackStarStudyPython -m "$mod.score" $verify $fresh B "$fresh/verify-B" "$verify/B" --first "$verify/A"
Invoke-BlackStarStudyPython -m "$mod.repeat" $verify runs/followup-reanalyzed.json --compare-logs
```

## Repeat one complete seed

Run the following separate 42-fit repeat from a clean source export.
This checks seed 11 across every architecture, order, rate, reader and
unit. The report compares tensor values, numerical histories and file
bytes separately. The restart files contain timings and optimizer state.
Identical tensors can yield different restart-file digests.

```powershell
Invoke-BlackStarStudyPython -m "$mod.repeat" runs/followup-seed11 runs/followup-seed11-comparison.json
```

With both the original runs archive and the 42-fit repeat, compare the
restart states. The extra directory copies one restart per seed-11
cell. The comparator checks all fields except the two timing measurements
`seconds` and `tokens_per_second`.

```powershell
$subset = Join-Path $repo "runs/first-seed11"
New-Item -ItemType Directory -Path $subset
foreach ($cell in Get-ChildItem -Path "runs/followup-original/study" -Directory -Filter "*-11") {
    $destination = Join-Path $subset $cell.Name
    New-Item -ItemType Directory -Path $destination | Out-Null
    Copy-Item -LiteralPath (Join-Path $cell.FullName "last.pt") -Destination $destination
}
Invoke-BlackStarStudyPython -m examples.check_restarts $subset runs/followup-seed11 runs/followup-restart-check.json
```

## Author new questions

For new questions omit `--key-file` when authoring A and B in a new
sibling directory. Copy **only** each `commitment.json` to a separate
folder under names `panel_A.json` and `panel_B.json`. Freeze both
commitments and a protocol before fitting. Supply that directory via
`--commitments` to inference, scoring, diagnostics and evidence export.
The current generator enforces separation from the original Academy II
support and between A and B. A new key alone cannot guarantee separation
from these released follow-up samples. Reserve new support for further
claims about transfer.
