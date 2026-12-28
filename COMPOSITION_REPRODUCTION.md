# Reproduce the compositional and geometric studies

Use the root of a checkout of `research/geometric-compositional-intelligence`.
The [report](COMPOSITION_REPORT.md) and [results index](results/composition/README.md)
cover six studies. They require no external service. Use a new output
directory under `runs/`. The data, example scripts, manifests and configs
are part of the checkout. The wheel contains the library and CLI.
Use a short path on a filesystem that supports hard links, such as NTFS
or ext4. Run one process at a time. The full replays do not run in CI.

## Install on Linux

Measured on Linux x86-64 with Python 3.12.14. The following pins match
the original CPU environment. The package's declared minima are broader.

```bash
set -eu
python3.12 -m venv .venv
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=314159
python -m pip install 'torch==2.16.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,research]' numpy==2.5.5 scipy==1.17.0 sympy==1.14.0 jsonschema==4.26.0 pytest==9.2.0 ruff==0.17.8
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

## Install on Windows with PowerShell

Windows execution, memory and wheel availability were not tested.
Use a short checkout path, e.g. `C:\bs`. Continue in the same session.
If a pin is unavailable, record the changed stack before interpreting
any last-place or training differences.

```powershell
$ErrorActionPreference = "Stop"
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Failed to create venv" }
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONHASHSEED = "314159"
function Invoke-CompositionPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Python failed with exit $LASTEXITCODE" }
}
Invoke-CompositionPython -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
Invoke-CompositionPython -m pip install -e ".[dev,research]" numpy==2.5.5 scipy==1.17.0 sympy==1.14.0 jsonschema==4.26.0 pytest==9.2.0 ruff==0.17.8
Invoke-CompositionPython -m pip check
Invoke-CompositionPython -m ruff check .
Invoke-CompositionPython -m ruff format --check .
Invoke-CompositionPython -m pytest -q
```

## Check existing measurements and exercise every path

In a full Git clone of the research branch,
`python -S -m examples.audit_composition_commits` checks the first-parent
order of design, protocol, fit locks, scores and replays against project
state. It checks that prior results, frozen designs, archived scoring
sources and first recorded measurements have the expected Git objects.
In PowerShell use `Invoke-CompositionPython -S -m examples.audit_composition_commits`.
This optional history check needs the branch history. The public data
checks below also work in a source ZIP. Commit order cannot establish
when an uncommitted local fit occurred or what someone saw.

The first command needs NumPy. It checks the public commitments,
training grids, sample counts, paired effects and intervals without
importing a trained model. The second recreates the overview tables.
The third runs all six smoke studies, using 51 small fits and the
geodesic controls. It reloads the saved weights and deliberately
interrupts each first-seed fit. Smoke inputs are separate, with four
updates per fit except six in A. They give no scientific estimate.

```bash
python -m examples.review_composition
python -m examples.summarize_composition runs/overview
diff -r results/composition/overview runs/overview
python -m examples.replay_composition runs/smoke --exercise-restart
```

```powershell
Invoke-CompositionPython -m examples.review_composition
Invoke-CompositionPython -m examples.summarize_composition runs/overview
foreach ($name in "summary.json","contrasts.csv","resources.csv") {
    $expected = (Get-FileHash "results/composition/overview/$name").Hash
    if ((Get-FileHash "runs/overview/$name").Hash -ne $expected) { throw $name }
}
Invoke-CompositionPython -m examples.replay_composition runs/smoke --exercise-restart
```

## Replay pilot and confirmation

This refits the published studies. Use `--study algebra`, `--study physics`,
`--study manifold`, `--study proof`, `--study locality` or `--study restoring`
to run just one. Stages are `smoke` (default), `pilot`, `confirm` or `both`.
With `both` each study's pilot and confirmation training locks precede
either evaluation. Confirmation uses the **published** pilot CPU
prefixes in B and F. Local timings do not change the compared checkpoints.

```bash
python -m examples.replay_composition runs/replay --stage both --exercise-restart
```

```powershell
Invoke-CompositionPython -m examples.replay_composition runs/replay --stage both --exercise-restart
```

Add `--strict` to the initial command for an exact check against the
first scores on the same software and hardware stack. This option
compares stage locks, scientific records, per-step histories, optimizer
and RNG digests, tensor digests, raw prediction digests, scientific
tables and geodesic paths. The comparison allows timing, restart and
checkpoint file encoding differences. Some tables are compared as
bytes, including gzip wrappers. A different architecture, BLAS,
compression implementation or kernel can cause a mismatch. Preserve
the entire replay if the exact check fails. Inspect the first differing
stage before making a numerical or scientific claim.

If interrupted, rerun **the same command** with `--resume` added.
Use the same directory, stage, study and flags. Completed outputs are
write-once. The plan binds the selected designs. Training resumes from
the last saved optimizer, scheduler, RNG and model state. A fit with no
checkpoint yet starts from the same initialization and frozen bank.
Prediction resumes between complete jobs. A partial lock, analysis or
geodesic calculation is retained in a staging directory and recomputed.
A completed replay refuses another resume. See
[interruption tests](tests/test_composition_replay.py).

For path `runs/replay`, each study has a subdirectory. A learned
study stores `<stage>/<arm>-<seed>/{last,best,step_N}.pt` when applicable,
per-fit history and hashes, `sealed/<stage>` for the training ledger and
evaluation tables, and `predictions-<stage>` for raw inference. C stores
its controls and raw paths in `manifold/sealed/<stage>`. The root
`complete.json` is published after all requested stages finish. Only
restore trusted local checkpoints. Review the recorded digests before
loading weights from any transferred archive.

## Inspect individual stages

The runner calls the existing training and scoring functions. For a
single registered stage these commands expose their boundaries. Use a
new directory even for smoke. For PowerShell substitute
`Invoke-CompositionPython` for `python` on each line.

```bash
python -m blackstar.composition.train algebra smoke runs/a/fit
python -m blackstar.composition.train algebra smoke runs/a/fit --seal runs/a/ledger
python -m blackstar.composition.score algebra smoke runs/a/raw runs/a/ledger --from-fits runs/a/fit
python -m blackstar.composition.score algebra smoke runs/a/raw runs/a/ledger --analyze runs/a/tables
python -m blackstar.composition.manifold smoke runs/c/tables --archive runs/c/paths.json.gz
```

For a new research design, preregister and freeze fresh groups before
fitting. To check the existing generators without changing the public
data, run the following. Published training uses the committed files
even after a local regeneration. Compare the canonical JSON hashes in
`index.json` first. On some platforms even converged numerical arrays
may differ at the bit level.

```bash
for study in algebra physics proof locality restoring; do
    python -m blackstar.composition.design "$study" "runs/design/$study"
    diff -r "results/composition/$study/design" "runs/design/$study"
done
python -m blackstar.composition.manifold freeze runs/design/manifold
diff -r results/composition/manifold/design runs/design/manifold
```

```powershell
foreach ($study in "algebra","physics","proof","locality","restoring","manifold") {
    if ($study -eq "manifold") {
        Invoke-CompositionPython -m blackstar.composition.manifold freeze "runs/design/$study"
    } else {
        Invoke-CompositionPython -m blackstar.composition.design $study "runs/design/$study"
    }
    $expected = (Get-FileHash "results/composition/$study/design/index.json").Hash
    if ((Get-FileHash "runs/design/$study/index.json").Hash -ne $expected) { throw $study }
}
```

## Check the original raw evidence

This optional check expects the **original** ignored files, with
paths beginning `runs/composition`. Extract that archive only in a
checkout where this directory is absent. The public recount and new
training do not require it. A new run has its own file digests and
timings. Do not substitute a replay for these files.

```bash
python -m examples.review_composition --archive runs/composition
```

```powershell
Invoke-CompositionPython -m examples.review_composition --archive runs/composition
```

The reader hashes the checkpoint files without deserializing them.
It checks the saved inference payloads, independently evaluates
polynomials with rational arithmetic, reconstructs physical observables
using NumPy and checks paths and proof steps. It never executes
predicted text. The compact public data support the paired recount even
when the full raw archive is unavailable.

## Resource planning

These measurements combine the first pilot and confirmation. The
[per-stage records](results/composition/overview/resources.csv) give
unrounded values. All times below are process CPU seconds. C combines
rollout and analysis in a single timer. Its path count includes both
dimensions, all three resolutions and all five algorithms.

| Study | Fits | Updates | Checkpoint records | Optimizer CPU s | Inference CPU s | Analysis CPU s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 136 | 57,600 | 352 | 242.04 | 301.09 | 9.07 | 462.2 |
| B | 208 | 62,400 | 566 | 76.52 | 186.59 | 9.50 | 429.0 |
| C | 0 | 0 | 0 | — | — | 40.07 combined | 271.5 |
| D | 8 | 2,400 | 16 | 1.63 | 3.51 | 1.21 | 314.0 |
| E | 24 | 7,200 | 48 | 39.76 | 1.54 | 0.20 | 330.4 |
| F | 32 | 9,600 | 79 | 14.67 | 95.77 | 2.53 | 365.4 |

The sum of those timers was 1,025.71 CPU s. They exclude environment
setup, data generation, general I/O, sealing, repeats and the separate
audits. Training alone reported 553.13 s of aggregate fit elapsed time,
including validation and checkpoint work. This overlaps optimizer time.
Do not add it again. CPU time for rollout is sensitive to the host.
One process can include earlier allocations in its high-water reading.
The peak observed in the original study was 484,634,624 bytes. The
code checks memory periodically and stops at a measured 3 GiB. This
does not guarantee an operating-system limit or Windows performance.

Budget at least 1 GiB of free storage per full replay in addition to
the checkout, installed environment and any downloaded archives. The
first raw studies occupy about 718 MiB on disk. The entire smoke replay
used about 24 MiB on this filesystem. Linux PowerShell 7.4.19 parsed
all five PowerShell blocks. With a Linux interpreter path and a fresh
output path it also ran the public recount and table checksum checks.
This only validates that subset on Linux.

## Inspect the paired differences and example paths

Run `python -m examples.explore_composition runs/comparisons.html`
to build a self-contained file with the standard library. In PowerShell
use `Invoke-CompositionPython` in place of `python`. Open the resulting
local HTML file in a browser. The viewer makes no network requests.

With the original archive available, use
`python -m examples.explore_composition runs/paths.html --archive runs/composition`.
This adds 1,720 confirmation paths at final weights. It checks each
payload against the published job hashes and recomputes the displayed
state NRMSE from the original FP64 samples. For B it uses the first
phase at all 24 larger amplitudes for the Duffing force and unit
harmonic models. For F it takes the first case of every combination
of size, topology and α at scale, giving 16 shapes. All five seeds
are available. The selected paths illustrate individual cases.
The paired comparisons use all registered observations.

### Installed-wheel check

The [validation receipt](results/composition/validation.json) records
the wheel hash, runtime and additional [strict replay](results/composition/wheel_replay.json).
The command used `--stage both --strict --exercise-restart`. This run
included checkpoint audits, output writes and comparisons. Total elapsed
time was 22 min 25 s, with a 623 MiB process peak. No hardware speed is
assumed for a different laptop.

For a separate Linux packaging check use a fresh Git checkout with
the environment above. The example stages the scripts, settings and
records outside the source tree. It verifies the actual import location
before executing smoke cases. This block assumes the prior Bash setup.

```bash
export SOURCE_DATE_EPOCH=1704067200
scratch=$(mktemp -d)
git archive HEAD | tar -x -C "$scratch"
python -m pip wheel --no-deps "$scratch" -w "$scratch/dist"
python -m pip install --no-index --no-deps --target "$scratch/installed" "$scratch"/dist/*.whl
mkdir "$scratch/review"
cp -r "$scratch/examples" "$scratch/configs" "$scratch/results" "$scratch/review/"
(
  cd "$scratch/review"
  export PYTHONPATH="$scratch/installed"
  python -c 'import blackstar, pathlib, os; assert pathlib.Path(blackstar.__file__).resolve().is_relative_to(pathlib.Path(os.environ["PYTHONPATH"]).resolve())'
  python -m blackstar request configs/verify_v3.json
  python -m examples.replay_composition runs/smoke --exercise-restart
)
```
