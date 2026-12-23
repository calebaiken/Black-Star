# Reproducing the structure and identification experiments

[Findings](AUTONOMOUS_INTELLIGENCE_REPORT.md) · [Protocol](AUTONOMOUS_INTELLIGENCE_PROTOCOL.md) · [Evidence index](results/autonomy/README.md) · [Primary effects](results/autonomy/overview/primary.md)

Use the root of `research/autonomous-compositional-intelligence`. The wheel
contains the library and CLI. Keep `examples/`, `configs/` and `results/` from
the same source revision for the studies. Include the full `results/`
tree. The data generator checks overlap with earlier releases and
needs their keys, including `results/composition/algebra/prior.json.gz`.
No training data download, GPU, Polyloquy, background service or
paid resource is required. Start each
independent run in an unused local directory under `runs/`. Records are
written once. Use a filesystem with hard links and same-volume atomic
renames. Use short NTFS paths on Windows, for example `C:\bs`.

| Goal | Local inputs | Training |
|---|---|---|
| Check published results | Source checkout | None |
| Inspect a learned plan | Source plus `readers.zip` or `weights.zip` | None |
| Repeat the first 580 prediction jobs | Source, `weights.zip` and `groups.zip` | None |
| Check the training loop | Source with included smoke fixtures | A few updates per condition |
| Regenerate the first studies | Source, pinned CPU environment | 456 fits plus checks |
| [Repeat the later study](#repeat-the-separate-occurrence-study) | Source and first designs | 56 fits, 58 prediction jobs |

If you have only Git, the full replay below builds every dataset and
checkpoint needed for all three packs. You can also regenerate the data
without fitting, or train just the readers. The full model pack needs
all 432 original scientific fits. It omits 24 development-only order
runs and the later occurrence study. The data pack contains the 100
original design files. The occurrence study uses these to exclude earlier
evaluation cases and draws new groups locally.

## Environment

The [audit](results/autonomy/baseline/audit.json) records Python 3.12.14 on
Linux x86-64. The first run used the versions below. Other kernels and
platforms can change floating-point results, symbolic behavior and file
encoding. A failed strict comparison deserves investigation. Keep such
outputs separately. PowerShell 7.4.19 on Linux parsed all eleven
blocks. With the Linux interpreter path it ran the public recount,
reader examples, wheel check and complete occurrence study including
the group and signed-error audits. Native Windows has not been validated.

### Linux with Bash

```bash
set -eu
python3.12 -m venv .venv
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=314159
python -m pip install 'torch==2.16.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,research]' numpy==2.5.5 scipy==1.17.0 sympy==1.14.0 jsonschema==4.26.0 pytest==9.2.0 ruff==0.17.8
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

### Windows 11 with PowerShell

Invoke the interpreter directly. No change to execution policy is needed.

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
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
}
Invoke-BlackStarPython -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
Invoke-BlackStarPython -m pip install -e ".[dev,research]" numpy==2.5.5 scipy==1.17.0 sympy==1.14.0 jsonschema==4.26.0 pytest==9.2.0 ruff==0.17.8
Invoke-BlackStarPython -m pip check
Invoke-BlackStarPython -m ruff check .
Invoke-BlackStarPython -m ruff format --check .
Invoke-BlackStarPython -m pytest -q
```

The remaining PowerShell blocks assume the same function and interpreter.
For a different version of a dependency, preserve `python -m pip freeze`
and note the change in your audit.

## Verify the public archive first

The result review checks the pre-inference seals, prediction manifests,
paired effects, grouping, counts and controls, without access to local
training runs. Add `--proofs` to reconstruct and verify every distinct
successful derivation. A separate check covers the depth extension.
The summary and figures are entirely regenerable from committed files.

```bash
python -m examples.review_autonomy --proofs
python -m examples.review_autonomy_height
python -m examples.summarize_autonomy runs/recount
python -m examples.autonomy_figures runs/figures
diff -r results/autonomy/overview runs/recount
diff -r results/autonomy/figures runs/figures
```

```powershell
Invoke-BlackStarPython -m examples.review_autonomy --proofs
Invoke-BlackStarPython -m examples.review_autonomy_height
Invoke-BlackStarPython -m examples.summarize_autonomy runs/recount
Invoke-BlackStarPython -m examples.autonomy_figures runs/figures
foreach ($pair in @("overview/recount","figures/figures")) {
    $src, $dst = $pair.Split("/")
    foreach ($file in Get-ChildItem "results/autonomy/$src" -File) {
        $copy = Get-FileHash "runs/$dst/$($file.Name)" -Algorithm SHA256
        if ((Get-FileHash $file.FullName -Algorithm SHA256).Hash -ne $copy.Hash) {
            throw "Changed $($file.Name)"
        }
    }
}
```

With full Git history, run `python -S -m examples.audit_autonomy_commits`
or `Invoke-BlackStarPython -S -m examples.audit_autonomy_commits`. This
walks first-parent order and compares Git objects, including all 496
inherited configurations and result files. A source ZIP lacks Git
history. The historical counterparts are `examples.audit_composition_commits`
and `examples.audit_jepa_commits`. For older experiments follow the
[composition](COMPOSITION_REPRODUCTION.md) and [JEPA](JEPA_REPRODUCTION.md)
instructions in separate output trees.

## Inspect a derivative without training

Place the small pack in `runs/packs/readers.zip`. Use the five confirmation
seeds 1811–1815. Choose `--reader upward6` or `--reader upward10` and either
`--schedule fixed` or `--schedule sweep`. Default is seed 1811, ten training
rounds and a single bottom-up sweep. Both training radii yielded the same
stored tensors for a given seed. The example script runs on CPU, reads
only the model, architecture and trusted manifests, and displays the
proposed plan before the separate SENTINEL verdict. Its scope is a
bounded, local mathematical string. Use the isolated NEXUS path for
external JSON requests.

```bash
python -m examples.inspect_autonomy_math runs/packs/readers.zip --readers-only
python -m examples.inspect_autonomy_math runs/packs/readers.zip '(x**3+2)/x' --readers-only --domain nonzero
python -m examples.inspect_autonomy_math runs/packs/readers.zip 'x/x' --readers-only
```

```powershell
Invoke-BlackStarPython -m examples.inspect_autonomy_math runs/packs/readers.zip --readers-only
Invoke-BlackStarPython -m examples.inspect_autonomy_math runs/packs/readers.zip "(x**3+2)/x" --readers-only --domain nonzero
Invoke-BlackStarPython -m examples.inspect_autonomy_math runs/packs/readers.zip "x/x" --readers-only
```

The first trace is [archived](results/autonomy/height/example.json). The
last request should report a nonzero obligation with no answer. To use
the complete `weights.zip`, substitute its path and omit `--readers-only`.
A decoded string and an affirmative verification are different fields.

## Replay prediction jobs from plain tensors

Use the same source and a little-endian CPU. Put the two complete packs
under `runs/packs/`. The reader reconstructs known CPU architectures using
trusted repository settings. It checks member names, sizes, layout, tensor
digests and finite values. It never loads a pickle from the packs. The data
pack includes development, inference and **separate** reference records.
Their canonical SHA-256 hashes are checked on unpack. Inference reads only
the allowed inputs. These public partitions must never be used for new
blind claims.

```bash
python -m examples.pack_autonomy verify runs/packs/weights.zip
python -m examples.pack_autonomy unpack runs/packs/groups.zip runs/unpacked
python -m examples.replay_autonomy_predictions runs/packs/weights.zip runs/unpacked --study height --stage confirm
python -m examples.replay_autonomy_predictions runs/packs/weights.zip runs/unpacked --output runs/portable.json
```

```powershell
Invoke-BlackStarPython -m examples.pack_autonomy verify runs/packs/weights.zip
Invoke-BlackStarPython -m examples.pack_autonomy unpack runs/packs/groups.zip runs/unpacked
Invoke-BlackStarPython -m examples.replay_autonomy_predictions runs/packs/weights.zip runs/unpacked --study height --stage confirm
Invoke-BlackStarPython -m examples.replay_autonomy_predictions runs/packs/weights.zip runs/unpacked --output runs/portable.json
```

The small height command covers 51 jobs. Full replay includes 580 jobs
across the two stages and all studies, including deterministic controls
and unsuccessful outputs. Compare the per-panel value hashes and counts
to [portable.json](results/autonomy/replay/portable.json). CPU time and
process high-water marks vary. It took 578 seconds including unpacking
and the example here. The highest reported process memory was 675 MiB.

## Rebuild only the data or train just the readers

To regenerate all 100 data records without fitting any model, use
`generate`. It requires a fresh local directory, a prospective output
name and the research dependencies. It checks all nine design commitments
before publishing the directory. The first line alone suffices to obtain
the data pack for prediction replay. To reproduce the five confirmation
readers, continue through `trained-readers` in that same directory.
Use the last line to test the new deep problems. The height collision
check requires the search and route designs even if no proof policy is
trained.

```bash
python -m examples.pack_autonomy generate runs/local/groups.zip runs/local/data
python -m examples.replay_autonomy runs/local/data --study reach --full --strict
python -m examples.pack_autonomy trained-readers runs/local/readers.zip runs/local/data
python -m examples.evaluate_autonomy_height runs/local/data --strict
```

```powershell
Invoke-BlackStarPython -m examples.pack_autonomy generate runs/local/groups.zip runs/local/data
Invoke-BlackStarPython -m examples.replay_autonomy runs/local/data --study reach --full --strict
Invoke-BlackStarPython -m examples.pack_autonomy trained-readers runs/local/readers.zip runs/local/data
Invoke-BlackStarPython -m examples.evaluate_autonomy_height runs/local/data --strict
```

A single `--study reach` fit grid can also start in a fresh directory
without materializing the other study splits. This suffices for extracting
the compact readers. Choose the four-line procedure above when checking
the separate height study as well.

## Train, save and resume

The smoke command runs all eight training studies sequentially on the
included fixtures. It trains, stops and resumes, loads weights, predicts
and grades. The following resume call checks that completed stages can
be revisited. A smoke score has no scientific meaning.

```bash
python -m examples.replay_autonomy runs/autonomy-smoke --exercise-restart
python -m examples.replay_autonomy runs/autonomy-smoke --resume
```

```powershell
Invoke-BlackStarPython -m examples.replay_autonomy runs/autonomy-smoke --exercise-restart
Invoke-BlackStarPython -m examples.replay_autonomy runs/autonomy-smoke --resume
```

The full command regenerates the frozen designs, checks commitments,
repeats all scientific fits in pilot and confirmation, includes the
development order comparison and evaluates the additional height
experiment with the same upward weights. Use a fresh root. Plan at
least 5 GiB free **after** installing dependencies for one run.
The first research files occupy about 2.1 GiB. A second independent
run needs a second output directory. Training checks for at least
2 GiB free before fitting and between jobs. Process memory is checked
at study boundaries and during training. The 3 GiB guard is a sampled
high-water check, not an operating-system memory reservation. Keep other
large workloads stopped on an 8 GB laptop.

```bash
python -m examples.replay_autonomy runs/autonomy-repeat --full --strict
python -m examples.repeat_autonomy runs/autonomy-repeat --uninterrupted --output runs/repeat-check.json
python -m examples.review_autonomy_height --work runs/autonomy-repeat --output runs/height-check.json
python -m examples.recheck_autonomy runs/autonomy-repeat runs/secondary
```

```powershell
Invoke-BlackStarPython -m examples.replay_autonomy runs/autonomy-repeat --full --strict
Invoke-BlackStarPython -m examples.repeat_autonomy runs/autonomy-repeat --uninterrupted --output runs/repeat-check.json
Invoke-BlackStarPython -m examples.review_autonomy_height --work runs/autonomy-repeat --output runs/height-check.json
Invoke-BlackStarPython -m examples.recheck_autonomy runs/autonomy-repeat runs/secondary
```

* The first command accepts `--exercise-restart` to force interruption
  at step 171 on the first seed of every condition. For actual interruption,
  rerun the original command with `--resume`, using the same root and
  settings. Use `--resume` on the secondary checker to resume completed
  analyses. Drop `--uninterrupted` from the repeat check for either
  restart case. The uninterrupted command above deliberately checks that
  no training cell was resumed.
* The repeat checks bind 456 fits, 136,800 updates, 1,048 tensor digests,
  the final validation records, optimizer and random state hashes,
  498 predictions and 4,646 comparisons to their first counterparts.
  The additional height review accounts for another 82 predictions and
  80 comparisons. The secondary command checks 57 records including the
  pooled bound, interval and group audits, confidence sets, amplitude,
  projection and extra search budget. Compare the digests in
  [checks.json](results/autonomy/replay/checks.json). Expect differences
  in seconds. Full timing depends on disk, CPU and library versions.
* Checkpoints live at `<root>/<study>/<stage>/training/<arm>-<seed>/`.
  Order fits add `order/` after the stage. `last.pt` is the resumable
  file. `best.pt` and available `step_240.pt` snapshots are evaluation
  artifacts. The step-240 comparison is called `before` in summaries. The scientific
  score always uses `last`. See the adjacent `fit.json` and the stage
  `lock/training.json.gz` for hashes and provenance. Trust only your own
  raw runs or an authenticated archive from a trusted source.
* To compare **original** files restored under `runs/autonomy/first`
  with a separate replay, run `python -m examples.compare_autonomy_restarts runs/autonomy/first runs/autonomy-repeat`.
  For PowerShell substitute `Invoke-BlackStarPython` for `python`.
  The first root must contain the exact archived bytes. A freshly trained
  replica will have timing differences even if weights agree. Use
  `python -m examples.review_autonomy --first runs/autonomy/first --proofs`
  for the original traces. Replays use the separate repeat checker.
* A full replay with `--study programs` includes the order comparison.
  `--study reach` trains just the four depth settings. Use the separate
  height instructions above for that subset. Standalone searches are `search`
  and `routes`. Standalone physical studies are `laws`, `response`,
  `signals` and `metrics`. Pass the same study to `examples.repeat_autonomy`
  for a partial replay. Only run the complete secondary suite after
  all its prerequisites are present.

## Build the three compact packs

These examples write into a new `runs/rebuilt/`. The first two can use
either the original training root or its complete strict replay. The
third extracts five distinct fitted models from the full weight pack.
The same digest serves both six- and ten-round schedules.

```bash
python -m examples.pack_autonomy data runs/rebuilt/groups.zip runs/autonomy-repeat
python -m examples.pack_autonomy models runs/rebuilt/weights.zip runs/autonomy-repeat
python -m examples.pack_autonomy readers runs/rebuilt/readers.zip runs/rebuilt/weights.zip
sha256sum runs/rebuilt/*.zip
```

```powershell
Invoke-BlackStarPython -m examples.pack_autonomy data runs/rebuilt/groups.zip runs/autonomy-repeat
Invoke-BlackStarPython -m examples.pack_autonomy models runs/rebuilt/weights.zip runs/autonomy-repeat
Invoke-BlackStarPython -m examples.pack_autonomy readers runs/rebuilt/readers.zip runs/rebuilt/weights.zip
Get-FileHash -Path runs/rebuilt/*.zip -Algorithm SHA256
```

| File | Bytes | Members | SHA-256 of first pack |
|---|---:|---:|---|
| `readers.zip` | 154,582 | 5 | `d55b082821ab9ad9ce8bc8f7eac7915c7d6d776a28e958507da06a2265bd6e61` |
| `weights.zip` | 13,058,934 | 424 | `509e2d6c9806c4fbdfb60d0792840b45cc362e1cb8523890357a93d802b9d987` |
| `groups.zip` | 43,394,279 | 100 | `5ddefd8604db1ccfe317b13c378135fff912b2d28bb230395deb121b565fa24d` |

The 424 blocks represent 432 final pilot and confirmation model instances.
The 24 order fits never score test predictions and are kept only in the
raw runs. Full weights and data packs matched byte-for-byte between the
original and the uninterrupted run. Gzip encoding on another platform
could change a file digest. Compare canonical records separately and
retain conflicting files for investigation. A checksum is useful only
when the expected value comes from a trusted source.

## Check the wheel outside the checkout

Build a wheel with `pip wheel --no-deps`. Install to an empty target in
a temporary directory and run from there. The following assumes the
environment already contains the prerequisites. The [installed receipts](results/autonomy/replay/installed.json)
record the actual clean-wheel tests, source commits and timings.

```bash
wheel_check="$(mktemp -d)"
python -m pip wheel --no-deps . -w "$wheel_check"
python -m pip install --no-deps --no-index --target "$wheel_check/installed" "$wheel_check"/*.whl
(
    cd "$wheel_check"
    export PYTHONPATH="$wheel_check/installed"
    python -c 'from pathlib import Path; import blackstar; assert Path(blackstar.__file__).resolve().is_relative_to(Path("installed").resolve()); from blackstar.autonomy.reach import Upward; print(Upward(6).rounds)'
    python -m blackstar schema
)
```

```powershell
$wheelCheck = New-Item -ItemType Directory -Path ([IO.Path]::Combine([IO.Path]::GetTempPath(), [guid]::NewGuid().ToString()))
Invoke-BlackStarPython -m pip wheel --no-deps . -w $wheelCheck.FullName
$wheel = Get-ChildItem $wheelCheck -Filter "*.whl"
$installed = Join-Path $wheelCheck "installed"
Invoke-BlackStarPython -m pip install --no-deps --no-index --target $installed $wheel.FullName
$previousPath = $env:PYTHONPATH
Push-Location $wheelCheck
try {
    $env:PYTHONPATH = $installed
    Invoke-BlackStarPython -c "from pathlib import Path; import blackstar; assert Path(blackstar.__file__).resolve().is_relative_to(Path('installed').resolve()); from blackstar.autonomy.reach import Upward; print(Upward(6).rounds)"
    Invoke-BlackStarPython -m blackstar schema
} finally {
    $env:PYTHONPATH = $previousPath
    Pop-Location
}
```

## Repeat the separate occurrence study

[Study report](AUTONOMOUS_OCCURRENCE_REPORT.md) ·
[Protocol](AUTONOMOUS_OCCURRENCE_PROTOCOL.md) ·
[Registration and data checks](results/autonomy/sites/lineage.json) ·
[First summaries](results/autonomy/sites/overview)

Check the public tables and exercise all seven readers in a small separate
directory. These commands work without the large designs.

```bash
python -m examples.review_autonomy_sites --output runs/sites-count
diff -r results/autonomy/sites/overview runs/sites-count
python -m examples.run_autonomy_sites runs/sites-quick --exercise-restart
python -m examples.run_autonomy_sites runs/sites-quick --resume
```

```powershell
Invoke-BlackStarPython -m examples.review_autonomy_sites --output runs/sites-count
foreach ($file in Get-ChildItem "results/autonomy/sites/overview" -File) {
    if ((Get-FileHash $file.FullName).Hash -ne (Get-FileHash "runs/sites-count/$($file.Name)").Hash) {
        throw "Different occurrence summary $($file.Name)"
    }
}
Invoke-BlackStarPython -m examples.run_autonomy_sites runs/sites-quick --exercise-restart
Invoke-BlackStarPython -m examples.run_autonomy_sites runs/sites-quick --resume
```

For the full comparison, use the unpacked design files. To run with
only Git, replace `unpack` with `generate` and supply a new path for
the zip file. If you have already run the first full grid, skip the
unpack line and use `runs/autonomy-repeat` for `runs/sites-repeat`
throughout. This adds a `sites/` subdirectory. If interrupted, add
`--resume` to the training command with the same root and settings.

```bash
python -m examples.pack_autonomy unpack runs/packs/groups.zip runs/sites-repeat
python -m examples.run_autonomy_sites runs/sites-repeat --stage both --strict
python -m examples.review_autonomy_sites --replay runs/sites-repeat --output runs/sites-replay.json
python -m examples.audit_autonomy_sites runs/sites-repeat --output runs/sites-groups.json
python -m examples.explain_autonomy_sites runs/sites-repeat --output runs/sites-explanation.json --abstentions runs/sites-abstentions.json
for name in groups explanation abstentions; do
    cmp "results/autonomy/sites/$name.json" "runs/sites-$name.json"
done
```

```powershell
Invoke-BlackStarPython -m examples.pack_autonomy unpack runs/packs/groups.zip runs/sites-repeat
Invoke-BlackStarPython -m examples.run_autonomy_sites runs/sites-repeat --stage both --strict
Invoke-BlackStarPython -m examples.review_autonomy_sites --replay runs/sites-repeat --output runs/sites-replay.json
Invoke-BlackStarPython -m examples.audit_autonomy_sites runs/sites-repeat --output runs/sites-groups.json
Invoke-BlackStarPython -m examples.explain_autonomy_sites runs/sites-repeat --output runs/sites-explanation.json --abstentions runs/sites-abstentions.json
foreach ($name in "groups", "explanation", "abstentions") {
    if ((Get-FileHash "results/autonomy/sites/$name.json").Hash -ne (Get-FileHash "runs/sites-$name.json").Hash) {
        throw "Different study audit $name"
    }
}
```

The [installed rerun](results/autonomy/sites/replay.json) matched 168
checkpoint tensor digests, 112 complete checkpoint files, all 58
prediction digests and 144 paired comparisons. The duration and memory
measurements and their enclosing file hashes can differ. Use
`--first runs/autonomy/sites-first` in
place of `--replay runs/sites-repeat` and omit `--output` only when
checking restored original files. With a full Git history, verify the
sequence with `python -S -m examples.audit_autonomy_sites_commits` or
`Invoke-BlackStarPython -S -m examples.audit_autonomy_sites_commits`.

## Keeping the evidence usable

The parent already held 470 result files totaling 133,511,765 bytes.
Keep the historical files and Git history. This branch keeps compact
aggregate tables, first scores, small smoke data, hashes and inspectable
proofs in Git. The full runs, prediction tapes, training logs, weights
and regenerated datasets stay outside it.

For future studies, retain immutable local snapshots by study and stage
under an ignored run root. Preserve SHA-256 of archive bytes, ordered
data and labels, individual tensor values, model outputs and non-timing
restart content, together with source commit and package versions. Keep
a second verified copy on storage approved for the project before any
retention change. Check a restore and the public receipt in a clean
directory. Prefer shipping the smallest relevant pack. Publishing
checkpoints to an external host, migrating old data or deleting local
experiments would require separate decisions. No such action is needed
for the commands here.
