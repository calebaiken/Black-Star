# Structure and identification evidence

[Research report](../../AUTONOMOUS_INTELLIGENCE_REPORT.md) ·
[First 72 differences](overview/primary.md) ·
[Eight later differences](sites/overview/primary.csv) ·
[Full-precision spreadsheet data](overview/primary.csv) ·
[CPU instructions](../../AUTONOMOUS_INTELLIGENCE_REPRODUCTION.md)

## Start with the question

| Evidence | Pilot | Confirmation | Unit for the main interval |
|---|---|---|---|
| Selection and joint training | [Programs](programs/pilot/review/means.csv) | [Programs](programs/confirm/review/means.csv) | AC tree shape |
| Training order on validation only | [Order](programs/pilot/order/review/means.csv) | [Order](programs/confirm/order/review/means.csv) | Validation tree |
| Counterfactual root decisions | [Reach](reach/pilot/review/means.csv) | [Reach](reach/confirm/review/means.csv) | Exchanged-leaf pair |
| Greater depth with fixed weights | [Height](height/pilot/means.csv) | [Height](height/confirm/means.csv) | Pair within depth, operator and domain |
| Address and context | [Sites](sites/pilot/review/means.csv) | [Sites](sites/confirm/review/means.csv) | Pair within outer and repeated operator |
| Measured forces and short histories | [Laws](laws/pilot/review/means.csv) | [Laws](laws/confirm/review/means.csv) | Shared initial group |
| Distinguishing weak repulsion | [Response](response/pilot/review/means.csv) | [Response](response/confirm/review/means.csv) | Graph with both signs |
| Latent dynamics and readout | [Signals](signals/pilot/review/means.csv) | [Signals](signals/confirm/review/means.csv) | Orbit within stiffness |
| Metric learning on a sphere | [Metrics](metrics/pilot/review/means.csv) | [Metrics](metrics/confirm/review/means.csv) | Angular speed |
| Reaching an ordered algebraic goal | [Search](search/pilot/review/means.csv) | [Search](search/confirm/review/means.csv) | Identity |
| Recurring and new proof motifs | [Routes](routes/pilot/review/means.csv) | [Routes](routes/confirm/review/means.csv) | Long motif |

The [overview](overview/totals.json) counts fits separately from forecasts
and effects. [Costs](overview/compute.csv) are sums over jobs except for
the process high-water mark. [Budget rows](overview/budgets.csv) include
supervision units and realized counts. [Encoder diagnostics](overview/signals.csv)
summarize within-fit samples with separate seed rows. Use
`python -m examples.summarize_autonomy runs/summary` to regenerate this
directory's `overview/` from its inputs. The [figures](figures) have a
separate [renderer](../../examples/autonomy_figures.py).

The [occurrence study](../../AUTONOMOUS_OCCURRENCE_REPORT.md) has its
own [lineage](sites/lineage.json), [design checks](sites/groups.json),
[first receipt](sites/overview/first.json), [costs](sites/overview/compute.csv)
and [training budgets](sites/overview/budgets.csv). Recount its tables
with `python -m examples.review_autonomy_sites --output runs/sites-count`.
Read [how plan errors propagated](sites/explanation.json) alongside
[the first unanswered cases](sites/abstentions.json). The [second run](sites/replay.json)
used a fresh wheel. The earlier `overview/` excludes this study.

## How to read a study

* `design/index.json` binds a configuration, ordered data and generator
  checks before fitting. Small `smoke_*.json.gz` files are fixtures. No
  smoke result enters the main tables. Rebuild the larger roles locally.
* `pilot/lock/` and `confirm/lock/` hold training and control commitments.
  `training.json.gz` includes per-fit initialization, order, exposure,
  label and optimizer settings, validation, RNG, file and tensor digests,
  cost, restart indicators and study-specific instrumentation. Raw files
  are kept in ignored run folders. `decision.json` records the separate
  confirmation gate with the complete fit grid.
* Each `review/` contains `analysis.json` and an ordered
  `inference.json.gz` ledger binding raw outputs and byte hashes.
  `means.csv` and `per_seed.csv` record metric levels, `paired.csv`
  records paired contrasts, and `effects.json.gz` preserves paired
  reanalysis with intervals. Empty metric cells indicate unavailable or
  inapplicable values. Coverage columns describe conditional estimates.
  A deterministic comparator is run once. The suffix `_runs` is the
  number of contributing records for a conditional summary.
* Development order follows `programs/<stage>/order/`. No test forecasts
  were produced there. Height has no training stage and records its
  measurements directly under `height/<stage>/`. [Schedule checks](height/confirm/schedules.json)
  include prediction equality between upward traversals.
* [Program statuses](programs/confirm/review/status.json.gz),
  [law estimates](laws/confirm/review/estimates.json.gz),
  [signal spectra](signals/confirm/review/spectra.json.gz) and
  [route motifs](routes/confirm/review/motifs.csv) supplement the mean
  tables. [Search](search/confirm/review/proofs.json.gz) and
  [route proofs](routes/confirm/review/proofs.json.gz) retain attempts
  and deduplicated checked paths. The same layout applies to pilot files.

## Checks and interpretation

[Chronology](chronology.json) and [height lineage](height/lineage.json)
record the order of specification, implementation, data lock, first
training, inference and decisions. The detailed [protocol](../../AUTONOMOUS_INTELLIGENCE_PROTOCOL.md)
and [follow-ups](../../AUTONOMOUS_IDENTIFICATION_FOLLOWUPS.md) identify
prospective work and analyses informed by the first data.

* [Baseline](baseline/audit.json), [first-run audit](first.json),
  [independent group checks](groups.json), [depth groups](height/groups.json)
  and [inference checks](height/checks.json).
* Same-cases analyses include [error locations](programs/localization.json.gz),
  [pooled capacity](programs/pooled.json), [inactive rules](reach/consequences.json.gz),
  [interval enclosures](reach/enclosures.json.gz), [independent regions](reach/regions.json.gz),
  [twin responses](twins), [support sets](confidence), [attenuation](amplitude),
  [sphere projection](projection) and [larger search budget](depth).
* [Installed replay](replay/installed.json), [uninterrupted training](replay/training.json),
  [final checkpoint comparison](replay/restarts.json), [mechanism checks](replay/checks.json)
  and [portable predictions](replay/portable.json). A [third pass](replay/fresh.json)
  used a new dependency installation with restart tests on the same Linux CPU.
  Independent references validate specific computations. No external
  replication is claimed.

The released groups, aliases, splits and seed banks now serve as public
regression data. Reserve new groups before testing new hypotheses.
