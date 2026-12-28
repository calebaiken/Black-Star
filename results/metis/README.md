# METIS measurement index

[Findings](../../METIS_REPORT.md) · [Reproduction](../../METIS_REPRODUCTION.md) ·
[Offline explorer](qualification/confirmation/index.html) · [Original refs](bases.txt)

Smoke and pilot contain development assessments only. Qualification adds
the confirmation records. Every `.json.gz` is a gzip-compressed JSON document.
No trained tensors or external data are required for recounting.

| Relative to a profile directory | Contents |
|---|---|
| `fit.json` and stage receipts | Settings, CPU seconds, elapsed time and observed process RSS in MiB |
| `{proof,clock}-development.json.gz` | Frozen training, development and calibration measurements, observable hashes, group commitments, specialist digests and successful proof traces |
| `{proof,clock}-confirmation.json.gz` | Separate exhaustive measurement rows after policy selection |
| `*-summary.json` | Registry order, success, unique hits, pairwise agreement, directed rescue fractions and cost distributions with 10th, 50th and 90th percentiles |
| `*-predictions.json.gz` | Per-seed outputs, decisions, training receipts and selected execution outcomes for measured policies. Records without outcome use paired lookup or abstain. |
| `development.json.gz`, `confirmation.json.gz` | Policy metrics, grouped differences, intervals, calibration bins and risk curves. Only confirmation H3 has a primary inference interpretation. |
| [Supplement](qualification/supplement.json) | Relative effects, strata, source forgetting and panel totals |
| [Conjectures](qualification/conjecture.json.gz) | Exact proposal events and selections on released regression cases |
| [Resolution audit](qualification/audit.json) | Historical proof replay and numerical refinement |
| [Independent refit](qualification/refit.json) | Counts passing exact tensor digest, probability, cost and decision comparisons |
| [Timing repeat](qualification/timing.json.gz) | Interleaved samples in seed-major then case order. Two triples per action contain routing CPU seconds, end-to-end CPU seconds and success. |
| [Figures](qualification/confirmation) | Standalone SVGs and the single-file HTML explorer |

Read observed `success` together with `verification` and `reason`. Proof `calls`
includes independent replay and `search_calls` is the bounded search component.
Clock `calls` counts a numerical grading attempt. `cost` is the bounded
regression label. `cpu` is in process seconds. `rss` is a sample of whole process
resident memory, including loaded libraries. Per-policy peak RSS is a sampled
maximum. The timing repeat also records the OS high-water mark.
