# Reproducing METIS on CPU

Use this research branch or its exact source archive from the repository root.
The starting revision alone predates METIS. Use fresh directories under
`runs/` for new work. Do not overwrite `results/`. The published cases are
now regression fixtures. New claims require new parents and a new registration.

[Protocol](METIS_PROTOCOL.md) · [Architecture](METIS_ARCHITECTURE.md) ·
[Report](METIS_REPORT.md) · [Evidence index](results/metis/README.md)

## Environment

Commands below are for Windows PowerShell. The measured system was Linux
x86-64, Python 3.12.14. Native Windows execution was not tested. In a POSIX
shell replace the first two commands with `python3.12 -m venv .venv` and
`source .venv/bin/activate`. Use the same python commands thereafter.
For the optional standalone checks on POSIX use
`export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,research]" "numpy==2.3.5" "scipy==1.17.0" "sympy==1.14.0" "jsonschema==4.26.0" "psutil==7.2.2" "matplotlib==3.10.8" "pytest==9.2.0" "ruff==0.17.8"
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q tests/test_metis.py
python -m pytest -q
```

Installing uses the existing research and development extras. There are no
pretrained downloads or service calls. The entry point sets one CPU thread
and deterministic PyTorch algorithms. Run a single command at a time on a
laptop. The study uses local SQLite locks and bounded in-memory tensors.
Do not run two writers on the same directory.

## Inspect or replay the evidence without local weights

Open [the self-contained viewer](results/metis/qualification/confirmation/index.html)
in a browser. Changing its threshold is exploratory. No server is needed.
For an inexpensive recount, or for separate scientific and training replays,
run the following commands. The first command only reads the two prediction
logs and outcome matrices. The files for the other commands must be new.

```powershell
python -c "from pathlib import Path; from blackstar.metis.reporting import recount; r=recount(Path('results/metis/qualification'),'confirmation'); print({k:v['primary']['interval'] for k,v in r.items()})"
python -m blackstar.metis replay results/metis/qualification
python -m blackstar.metis.audit results/metis/qualification runs/checks/audit.json
python -m blackstar.metis.refit results/metis/qualification runs/checks/refit.json
python -m blackstar.metis.supplement results/metis/qualification runs/checks/supplement.json
```

The replayer rebuilds the two banks and specialist weights, checks summaries,
requests and group keys, reruns every strategy and reconstructs stored proofs.
It checks physical metrics at rtol 1e−8 and atol 1e−11. It does not demand
identical wall times. The separate audit repeats the historical easy panel,
checks the reference via RK45 and halves the integration step. The refit
starts fresh in-memory databases and uses the archived labels, including
the original clock CPU measurements. It checks both checkpoint tensor digests,
all base-arm probabilities, costs and choices, and the primary thresholds.
This is a same-runtime comparison. Serializations may differ even when tensors
match. Different BLAS kernels or platforms can preclude exact replay.

## Smoke, interruption and resume

```powershell
python -m blackstar.metis all runs/metis-smoke
python -m blackstar.metis diagnose runs/metis-restart
python -m blackstar.metis fit runs/metis-restart --jepa --stop 3
python -m blackstar.metis fit runs/metis-restart --jepa
python -m blackstar.metis evaluate runs/metis-restart --jepa
python -m blackstar.metis report runs/metis-restart
python -m blackstar.metis replay runs/metis-restart
```

The first line is a separate default smoke run. The archived smoke receipts
used the interrupted path. Fit automatically resumes a matching database.
`--stop` interrupts the first fit at the specified step. Checkpoints contain
model and optimizer tensors, step, digest and an input/configuration binding.
The two-phase schedule, full batches and shifts are reconstructed from step
and seed. After an unplanned interruption rerun the same command to continue
from the last committed checkpoint. Incomplete measurement files must be
regenerated. Evaluation loads complete checkpoints and will not train missing
routers. It reconstructs the fixed specialists locally.

## Pilot and qualification

```powershell
python -m blackstar.metis all runs/metis-pilot --profile pilot --jepa
python -m blackstar.metis diagnose runs/metis-q --profile qualification
python -m blackstar.metis fit runs/metis-q --profile qualification --jepa
python -m blackstar.metis evaluate runs/metis-q --profile qualification --jepa
python -m blackstar.metis confirm runs/metis-q --profile qualification --jepa
python -m blackstar.metis report runs/metis-q
python -m blackstar.metis replay runs/metis-q
python -m blackstar.metis.timing runs/metis-q runs/metis-q/timing.json.gz
python -m blackstar.metis conjecture runs/metis-q --profile qualification
python -m blackstar.metis.supplement runs/metis-q runs/metis-q/supplement.json
```

`all` stops at the development report even for qualification. Confirmation is
explicit, uses width 32 and 100 updates, and saves choices before generating
the exhaustive diagnostic. The study included `--jepa` for the four clock
interventions only. Omitting the option throughout leaves the supervised
comparisons enabled. For a development variant, use a fresh root with e.g.
`python -m blackstar.metis all runs/metis-64 --profile pilot --width 64 --updates 60`.
Choose an even number of updates. A fresh census gives different timing labels
and may change the cheapest action and learned weights. Use the archived refit
to separate timing variation from optimization.

The first diagnostic measurements used `experiment.diagnose` directly in one
serial Python process, in smoke, pilot and qualification order. Stage receipts
for fit, evaluation and confirmation record their actual paths. The separate
conjecture run used `runs/conjecture` and was collated into the qualification
archive. Outputs include the original grade matrices, traces, all first scores
and timing samples. Checkpoints stay local. The plotter regenerates SVGs and
a portable HTML file in the split directory.

## Resource planning and checks

On this Linux CPU allow roughly 15–30 seconds for smoke, 1–3 minutes for
pilot and 6–12 minutes for qualification, plus replays. Laptop times can be
longer. Qualification used about 67 CPU seconds to fit, 69 for development
evaluation and 162 for confirmation including rebuilding the census. The
initial train/development/calibration strategy executions took another
56 seconds, excluding data generation and specialist setup. The interleaved
repeat reached 468.7 MiB OS peak RSS. Reserve at least 1 GiB working memory
and 500 MiB free for study files in addition to the Python installation.
These are estimates, not enforced process limits. The benchmark caps strategy
work and uses sequential training. A process-level out-of-memory event or
timeout invalidates an incomplete stage.

The installed-wheel smoke, package dependency check, formatter, linter,
all 1,251 tests and the recorded scientific and training replays passed in
the measured environment. Pytest emitted one third-party AnyIO deprecation
warning. The existing operator audit verified its frozen hashes and reported
65 fresh-draw floating-point differences up to 1.11×10⁻¹⁶.
