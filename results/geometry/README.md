# Reading the geometry evidence

[Preregistration](../../GEOMETRIC_REASONING_PROTOCOL.md) ·
[Definitions](../../GEOMETRY_ARCHITECTURE.md) ·
[Study report](../../GEOMETRIC_DYNAMICS_REPORT.md) ·
[Commands](../../GEOMETRY_REPRODUCIBILITY.md)

## Before inference

* [Baseline](baseline.json) lists the audited ancestor revisions, package
  versions and the clean test run. [Fixtures](fixtures.json) contains
  SENTINEL reports, measured FP64 residuals and negative controls.
* [Design index](design/index.json) contains canonical SHA-256 digests of
  the [configuration](../../configs/geometry.json), descriptors and paired
  schedules. `graph` uses integer coordinates, momenta and masses. Each
  `oscillator` group has a turning amplitude, initial phase and driving clock.
  A single integer key identifies each input row within its stage.
* [Pilot](pilot/lock.json) and [confirmation](confirm/lock.json) commit
  the corresponding `training.json.gz`. Each fit includes model and runtime
  metadata, initial tensor digest, exposure and schedule hashes, validation
  history, checkpoints, CPU time, elapsed time and process peak memory.
  The [prefix rule](pilot/budget.json) is calculated only from pilot timings.
* Checkpoint paths in the optional raw archive are
  `<stage>/<system>_<method>-<seed>/{last,best,step_K}.pt`. Several snapshot
  roles can refer to the same optimizer step. The primary role is `last`.
  The original model weights and trajectories stay outside Git.

## After inference

| File | Contents |
| --- | --- |
| [Pilot analysis](pilot/evaluation/analysis.json) · [Confirmation analysis](confirm/evaluation/analysis.json) | All six primary differences, intervals and decisions, per-system timing and payload hashes |
| [Estimates](confirm/evaluation/estimates.csv) · [Pilot](pilot/evaluation/estimates.csv) | Absolute errors by model, split and checkpoint, sample SD, paired bootstrap intervals and seed values |
| [Contrasts](confirm/evaluation/contrasts.csv) · [Pilot](pilot/evaluation/contrasts.csv) | Paired differences, first minus second. The step number can differ between methods under `compute`. |
| [Per seed](confirm/evaluation/per_seed.csv) · [Pilot](pilot/evaluation/per_seed.csv) | Actual updates, exposure, optimizer CPU seconds and mean errors |
| [Equivariance](confirm/evaluation/symmetry.csv) · [Pilot](pilot/evaluation/symmetry.csv) | Force and step-map consistency under each group action on separate configurations |
| [Controls](confirm/evaluation/controls.csv) · [Pilot](pilot/evaluation/controls.csv) | Reference and known-law methods. Zero reference state error is a self-comparison. |
| [Reference checks](confirm/evaluation/reference.json) · [Pilot](pilot/evaluation/reference.json) | Refinement and closed-form discrepancies, reference invariants |
| [Per-path data](confirm/evaluation/trajectories.json.gz) · [Pilot](pilot/evaluation/trajectories.json.gz) | Frozen diagnostics, controls, group definitions, original path tensor digests and transformation results |

The gzip payloads use UTF-8 JSON. For example, in the confirmation path
data follow `harmonic → models → action_phase → 201 → last → ood →
circular_mse`. The 96 entries are 24 amplitude groups in descriptor order,
each with four adjacent phases. Spring data follow increasing particle
count. The `strata` array labels each group. Transformations reuse the
same parent configuration. No seed is assigned to a deterministic control.

Fields with no physical meaning for a condition are absent. An unresolved
per-path quantity becomes JSON null. Means for a secondary metric use
groups with all views resolved. Missing groups suppress its interval.
The CSV files list the number of resolved group–seed cells. The tables
use units of the dimensionless equations, radians for phase, seconds for CPU
time and bytes for peak memory. A lower error is better. Coverage is a
fraction and signed phase drift distinguishes lead from lag.

[Engineering validation](validation.json) names the source revision
tested after the particle scope checks and the hashes from a full rescore
of the original checkpoints. It separates wheel import checks, smoke
results and archive comparisons from the registered measurements.

## Recount and repeat

[Standard-library review](../../examples/review_geometry.py) recalculates
the main differences and counts directly from these records. The optional
[NumPy path audit](../../examples/check_geometry_paths.py) reads the raw
state tensors from `score-<stage>/<system>.pt`. It compares a second
fixed-grid integration and a separate paired interval implementation.
[Angular speed](../../examples/audit_action_speed.py) is an exploratory
diagnostic proposed after pilot scores. It computes the scalar derivative
from saved tanh weights without invoking the learned transition.

[Replay](../../examples/replay_geometry.py) compares restart contents
separately from checkpoint-file hashes. Timing differences affect the
serialized final state. Reruns use the same code and CPU environment.
They do not add new seeds, physical laws or independent data.

| Additional audit | Pilot | Confirmation |
| --- | --- | --- |
| State diagnostics and paired interval recount | [Pilot path check](pilot/path_check.json) | [Confirmation path check](confirm/path_check.json) |
| Same-code run, deliberate restarts and bytes vs contents | [Pilot repeat](pilot/replay.json) | [Confirmation repeat](confirm/replay.json) |
| Exploratory harmonic angular speeds from the two trained action networks | [Pilot derivatives](pilot/action_speed.json) | [Confirmation derivatives](confirm/action_speed.json) |
| Exploratory Duffing step refinement and continuous escape for selected extremes | [Pilot cases](pilot/duffing_escape.json) | [Confirmation cases](confirm/duffing_escape.json) |

[The Duffing audit](../../examples/audit_duffing_escape.py) refines every
larger-amplitude trajectory of the two final separable models. Its exact
check uses the largest absolute displacement per method and stage.
The `selected` records use zero-based indices and paths in descriptor order.
For a criterion selected after scoring, the certificates apply only to the
specified potentials and starting states. Neither exploratory audit enters
the six primary decisions.
