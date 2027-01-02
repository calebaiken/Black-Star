# Reproducing Black Star on CPU

Use a checkout of this branch for the scripts, settings and records. Run
commands from its root in a fresh folder for each experiment. The installed
wheel includes the Python library and CLI. It omits study scripts under
`examples/`, settings, trained weights and recorded data. Do not write to
`results/` when repeating an experiment.

For METIS use the [CPU and PowerShell guide](METIS_REPRODUCTION.md).
It separates a new label census, fixed-label refitting and independent replay.

For the discovery CLI, both domain pilots and the transfer qualification replay, use the [PowerShell reproduction guide](DISCOVERY_REPRODUCTION.md).

For **structure and identification**, the [CPU guide](AUTONOMOUS_INTELLIGENCE_REPRODUCTION.md)
covers public result checks, interrupted smoke runs, full paired replay,
isolated wheels and portable model packs. Start with
`python -m examples.review_autonomy` and the [evidence index](results/autonomy/README.md).
Released groups are regression fixtures.

For **auxiliary latent prediction**, [follow the JEPA guide](JEPA_REPRODUCTION.md).
It includes Linux and PowerShell commands for public recounts, separate
smoke cases, strict paired refits, deployment without the training head
and an offline visualization. Full runs require the research extra.

For **geometric and compositional research**, use the [Linux and
PowerShell instructions](COMPOSITION_REPRODUCTION.md). Check public
tables with `python -m examples.review_composition`. To test every
study in sequence, run `python -m examples.replay_composition runs/composition-smoke`
once in a fresh directory. Full reruns are opt-in.

For **geometric reasoning**, use the [CPU and PowerShell guide](GEOMETRY_REPRODUCIBILITY.md).
It covers the standard-library recount, fresh study generation, a three-step
smoke test, resumable fits, scoring, archive checks and interrupted replay.
The [report](GEOMETRIC_DYNAMICS_REPORT.md) separates same-code repeats
from independent numerical checks.

For the **Academy II follow-up** use the [five-seed PowerShell guide](ACADEMY_FOLLOWUP_REPRODUCTION.md).
It separates the portable integrity check, regrading without training,
the 210-fit order and operand sweep and a clean seed-block repeat.

For **Academy II** use the [dedicated PowerShell guide](ACADEMY_II_REPRODUCTION.md)
for both archive checks, the separate external sampler, and the exact
training, scoring and repeat commands. Its 63 fits use a separate workspace
and fresh weights.

## Tested environment

Linux x86-64, Python 3.12.14, PyTorch 2.16.0+cpu, NumPy 2.5.5, SciPy 1.17.0,
SymPy 1.14.0, jsonschema 4.26.0, pytest 9.2.0 and Ruff 0.17.8. Use one CPU
thread per experiment. The study entry points set PyTorch's thread count.
For a laptop, run these commands sequentially. All requested scientific
studies completed on CPU. No CUDA, credentials, external data or paid
infrastructure are required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "numpy==2.5.5" "scipy==1.17.0" "sympy==1.14.0" "jsonschema==4.26.0" "pytest==9.2.0" "ruff==0.17.8" -e ".[dev,research]"
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

On Linux use `source .venv/bin/activate` for activation. These dependency
versions describe the measured environment, a narrower set than the
supported library range. The optional `research` dependencies add adaptive
solvers, quadrature and statistical tools. [CPU CI](.github/workflows/cpu.yml)
also installs a wheel outside the checkout and reloads a short fit. The
study scripts use relative paths and should run from the checkout even
when the library is installed.

## Small checks and local inference

```powershell
python -m blackstar request configs/verify_v3.json
python -m blackstar train configs/quick.json runs/smoke
python -m blackstar evaluate runs/smoke/small-mixed-7/last.pt
python -m blackstar.guidance.study runs/mechanical-smoke --smoke --systems harmonic
python -m blackstar.benchmarks_v2.operator runs/operator-smoke --smoke --system heat
```

The checker's answer for the first request is `INCOMPLETE_SOLUTION`.
The quick run only checks the training path. For a working hybrid demo
train one pair, using a separate directory from the full comparison.

```powershell
python -m blackstar.generalization.train runs/demo --methods D_extract nmu --seeds 17
python -m blackstar inspect runs/demo/D_extract-17/last.pt
python -m blackstar predict runs/demo/D_extract-17/last.pt "diff 54*x**13+3"
python -m blackstar evaluate runs/demo/D_extract-17/last.pt
python -m blackstar request configs/hybrid_v05.json --checkpoint runs/demo/D_extract-17/last.pt --arithmetic-checkpoint runs/demo/nmu-17/last.pt
```

The evaluated decoder covers only the public training and validation rows.
With the original weights the direct answer was `326*x**2`. The last command
rejects it and returns `702*x**12` from `G_nmu`. Read the attempt reports,
route and checkpoint hashes. A different input can leave all attempts
unverified and the answer null.

## Original files and their integrity

Original fits were kept in the ignored `runs/v05/` directory. The demo
and full study archives each include both seed 17 models. Choose one
trusted archive, check its SHA-256 below and extract it into a fresh
checkout with no existing `runs/v05/`. Skip the training command.
The checker takes `runs/v05` as its root. The archived models sit one
directory deeper in `runs/v05/paired`.

For the demo, verify that both file hashes match before inference.

```powershell
python -m examples.check_artifacts runs/v05 --demo
python -m blackstar request configs/hybrid_v05.json --checkpoint runs/v05/paired/D_extract-17/last.pt --arithmetic-checkpoint runs/v05/paired/nmu-17/last.pt
```

For the full archive, run `python -m examples.check_artifacts runs/v05`
before the same inference command. It checks all 790 original checkpoints
and 125 text prediction files without deserializing weights. It compares
bytes with the committed manifests and ignores other files, such as
training logs and the six numerical reference tensors. Neither
archive is needed to run a new experiment. The original private workspace
archives have these SHA-256 digests. Check an archive on Windows using
`Get-FileHash -Algorithm SHA256 <file>` or on Linux using `sha256sum <file>`.
A new local training run produces different timing metadata.

| Archive | Bytes | SHA-256 |
| --- | ---: | --- |
| Black-Star-hybrid-demo.zip | 11,610,330 | `ab264cb9cee5e77dfeac4efddc55772279a3a3f5e67a8a4bc354a3f01f9e74fd` |
| Black-Star-Mathematical-Transfer.zip | 473,398,653 | `180a3892b3564dd4929609dfb4414d9dfa07088daafd4b6ec5e377f1b68c03c6` |

| Path under runs/v05 | Files | Record |
| --- | ---: | --- |
| `paired/<method>-<seed>/{last,best}.pt` | 180 | [Transfer](results/v05/training.json) |
| `followup/<method>-<seed>/{last,best}.pt` | 70 | [Sensitivity](results/v05/followup.json) |
| `width/<method>-<seed>/{last,best}.pt` | 50 | [Operand widths](results/v05/width_training.json) |
| `guidance/<system>/<method>-<seed>/model.pt` | 420 | [Mechanical study](results/v05/guidance.json) |
| `legacy/<method>-<seed>/model.pt` | 35 | [Historical settings](results/v05/guidance.json) |
| `operator/<system>/<method>-<seed>/model.pt` | 20 | [Periodic fields](results/v05/operators.json) |
| `pinn/<method>-<seed>/model.pt` | 15 | [Trajectory fit](results/v05/pinn.json) |
| `final/<seed>/<method>.jsonl` | 125 | [Per-seed scores](results/v05/scores.json) |

`last.pt` includes optimizer, scheduler, generator states, histories and
timings. `best.pt` stores validation-selected weights. All reported primary
transfer comparisons score `last.pt`. `model.pt` is specific to its study.
For historical Dynamics paths see [the audit](AUDIT_V03.md) and
[the original manifest](results/transfer.json).

## Dynamics and Verification

```powershell
python -m examples.audit_v03 runs/repeat-v03 --rerun
python -m examples.adversaries results/v04/blind.seed
python -m examples.verify_study --output runs/repeat-dev.json
python -m examples.verify_study --split blind --seed-file results/v04/blind.seed --output runs/repeat-held.json
python -m examples.structural_claims results/v04/structural.seed
python -m examples.score_structural results/v04/structural.seed runs/repeat-structural.json
python -m examples.audit_integer_sets runs/integer-sets.json
```

Compare ordered verdict hashes, decision counts and subgroup results with
[the first runs](VERIFICATION.md). These keys are public. Reusing them is a
regression check. A new blinded study requires a fresh commitment.

## Full transfer study

Use `runs/repeat` as a new root. The first command creates the records
directory. Complete each step before proceeding. Training groups `small`,
`nano` and `arithmetic` can be selected with `--group`, and individual
training seeds with `--seeds`. All 90 fits must be present for the lock.
If interrupted, append `--resume` to the training command using the
same settings, runtime and path. The manifest checks paired initialization,
token counts, exposure counts, best and last steps, parameters, and hashes.

```powershell
python -m blackstar.generalization.partition results/v05/final.seed --inventory runs/repeat/records/partitions.json
python -m blackstar.generalization.train runs/repeat/paired
python -m blackstar.generalization.manifest runs/repeat/paired --output runs/repeat/records/training.json
python -m blackstar.generalization.evaluate runs/repeat/paired runs/repeat/final --seed-file results/v05/final.seed --lock runs/repeat/records/training.json
python -m blackstar.generalization.report runs/repeat/final runs/repeat/records/training.json runs/repeat/records
python -m blackstar.generalization.followup runs/repeat/followup --group arithmetic
python -m blackstar.generalization.followup runs/repeat/followup --group readers
python -m blackstar.generalization.analyze_probes runs/repeat/paired runs/repeat/followup runs/repeat/records/followup.json
```

Without `--seed-file` the evaluator uses development rows only. The JSONL
order for full evaluation is development, released test, paired views.
The probe analysis checks the original NMU weight hashes by design. Keep
failed comparisons and investigate version or platform differences.

### Operand width

Run after the previous two studies. The five fixed raw readers reuse
earlier weights. The other 25 fits produce 50 new files.

```powershell
python -m blackstar.generalization.width_train runs/repeat/width
python -m blackstar.generalization.width_train runs/repeat/width --lock runs/repeat/records/width_training.json
python -m blackstar.generalization.width_eval runs/repeat/paired runs/repeat/followup runs/repeat/width runs/repeat/records/width_training.json results/v05/width.seed runs/repeat/records/width.json
python -m examples.audit_width runs/repeat/records/width_overlap.json --records runs/repeat/records
```

## Mechanical, field and pilot studies

The following commands use the records directory created above. For a
standalone run create it first with
`python -c "from pathlib import Path; Path('runs/repeat/records').mkdir(parents=True)"`.

```powershell
python -m blackstar.guidance.study runs/repeat/guidance
python -m blackstar.guidance.legacy runs/repeat/legacy
python -m blackstar.guidance.analysis runs/repeat/guidance runs/repeat/legacy runs/repeat/records
python -m blackstar.guidance.phase runs/repeat/guidance runs/repeat/records/phase.json
python -m blackstar.benchmarks_v2.numerical runs/repeat/records/numerical.json
python -m examples.audit_operator_inputs --output runs/repeat/records/local_draws.json
python -m blackstar.benchmarks_v2.operator runs/repeat/operator
python -m blackstar.benchmarks_v2.calibration runs/repeat/operator runs/repeat/records/operators.json
python -m blackstar.benchmarks_v2.pinn runs/repeat/pinn runs/repeat/records/pinn.json
python -m blackstar.benchmarks_v2.pilots runs/repeat/records/pilots.json
```

The operator study reads [lossless decimal encodings](results/v05/operator_inputs)
of the original double-precision functions and unit Gaussian noise.
The training path reads only the train and validation files. Fresh generated
values may differ between CPUs. The audit reports differences against local
redraws, while the exact original fingerprint checks remain mandatory.
Custom seeds and reduced smoke runs still draw new inputs. Derived fields,
training results and FFT values can still depend on the platform. An
[additional fit of all 20 operators](results/v05/operator_recheck.json)
matched every original checkpoint and all 180 prediction fingerprints on
the study machine. This extra check is outside the main timing totals.

The phase diagnostic requires the published harmonic weight hashes.
Archive the raw traces alongside [all-step cosines](results/v05/gradient_cosines.json.gz).
The gzip series rounds cosines to seven decimals. The archived traces
retain full diagnostic precision.

## Agreement and differences

```powershell
python -m examples.audit_v05 runs/repeat/records runs/repeat/audit.json --complete
python -c "from pathlib import Path; assert Path('runs/repeat/records/phase.json').read_bytes() == Path('results/v05/phase.json').read_bytes()"
```

The [complete repeat](results/v05/complete_audit.json) retrained all
**640** fits in fresh directories. The [initial 615](results/v05/repeat_audit.json)
and the [25 new readers](results/v05/width_repeat.json) are also recorded
separately. All 16 compared records agreed after separating elapsed-time
fields and checkpoint file hashes. All 790 weight hashes and all 335
prediction hashes matched (125 JSONL files, 180 field prediction tensors
and 30 reader prediction sets). Of 790 checkpoint file hashes, 640
matched exactly. All differences were in resumable checkpoints.
[90 primary](results/v05/transfer_restarts.json),
[35 follow-up](results/v05/followup_restarts.json) and
[25 width](results/v05/width_restarts.json) restart states agreed after
excluding elapsed seconds and throughput. These checks require both sets
of checkpoints.

```powershell
python -m examples.check_restarts runs/v05/paired runs/repeat/paired runs/repeat/paired-restarts.json
python -m examples.check_restarts runs/v05/followup runs/repeat/followup runs/repeat/followup-restarts.json
python -m examples.check_restarts runs/v05/width runs/repeat/width runs/repeat/width-restarts.json
```

[Re-evaluating all locked weights](results/v05/scope_check.json) after the
domain checks changed also preserved all transfer scores and 125 prediction
hashes. Platform, library and reduction-order differences can affect exact
reproduction. An independent implementation or external group has yet to
replicate the learning results. The [numerical controls](BENCHMARKS.md) and
[adaptive audit](AUDIT_V03.md) test particular equations independently.

## Resource measurements

Linux process profiles use CPU seconds (user plus system), elapsed seconds
and peak resident set. Some processes ran concurrently. Summed elapsed
seconds estimate sequential execution on this machine. The largest measured
process used 452,844 KiB (442 MiB). Allow extra memory for the operating
system, package installation and isolated worker processes. Ordinary CPU
workflows fit comfortably inside the 8 GB target when run one at a time.
The original weights occupy 497,864,494 bytes including optimizer state.
Predictions occupy another 20,378,422 bytes. Allow about 1 GiB per complete
study including traces, plus the Python environment. These are Linux
measurements. Windows execution and timing were not tested.

| Profile | CPU seconds | Sum of elapsed seconds |
| --- | ---: | ---: |
| [Primary fits](results/v05/costs.json) | 1,488.6 | 1,492.4 |
| [Decoding and scoring](results/v05/evaluation_costs.json) | 483.2 | 484.6 |
| [Mechanical studies](results/v05/guidance_costs.json) | 401.3 | 405.2 |
| [Reference and operator studies](results/v05/operator_costs.json) | 115.1 | 115.2 |
| [Follow-up and PINN](results/v05/supplement_costs.json) | 142.4 | 145.1 |
| [Pilots](results/v05/pilot_costs.json) | 3.2 | 3.2 |
| [Original phase diagnostic](results/v05/repeat_costs.json) | 6.4 | 6.4 |
| [Width study](results/v05/width_repeat.json) | 131.3 | 134.4 |
| First profiled runs | 2,771.7 | 2,786.6 |
| [Fresh repeat including phase](results/v05/repeat_costs.json) | 2,545.4 | 2,584.9 |
| [Fresh width repeat](results/v05/width_repeat.json) | 123.4 | 134.6 |
| Full repeat | 2,668.8 | 2,719.4 |

These totals exclude development runs, installation, separate aggregation,
the historical audit, CI and later regression checks. Large Genesis and
Proto training costs remain unmeasured. See [historical memory estimates](RESEARCH.md).
