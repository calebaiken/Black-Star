# Evidence for the JEPA auxiliary experiments

[Report](../../JEPA_REPORT.md) · [All 80 confirmation comparisons](CONFIRMATION.md) ·
[CPU commands](../../JEPA_REPRODUCTION.md) · [Theory](../../JEPA_ARCHITECTURE.md) ·
[Study and commit index](../../PROJECT_STATE.json)

The research branch tests a training-only prediction head in three studies.
All six sets of scores here are the original observations. Smoke groups
are separate. Weights, per-job logs and large raw outputs stay under
`runs/`. Reruns use new paths. All released data are now public fixtures.

## Where to start

| Study | Frozen evidence | Pilot and selection | Confirmation |
| --- | --- | --- | --- |
| H · harmonic | [Protocol](../../JEPA_PROTOCOL.md), [settings](../../configs/jepa_harmonic.json), [design](harmonic/design/index.json) | [First means](harmonic/pilot/evaluation/means.csv), [selection](harmonic/selection.json) | [Lock](harmonic/confirm/lock.json), [means](harmonic/confirm/evaluation/means.csv), [effects](harmonic/confirm/evaluation/analysis.json) |
| T · other physics | [Protocol](../../JEPA_TRANSFER_PROTOCOL.md), [settings](../../configs/jepa_transfer.json), [design](transfer/design/index.json) | [First means](transfer/pilot/evaluation/means.csv), [selection](transfer/selection.json) | [Lock](transfer/confirm/lock.json), [means](transfer/confirm/evaluation/means.csv), [effects](transfer/confirm/evaluation/analysis.json) |
| X · expression trees | [Protocol](../../JEPA_COMPOSITION_PROTOCOL.md), [settings](../../configs/jepa_trees.json), [design](trees/design/index.json) | [First means](trees/pilot/evaluation/means.csv), [selection](trees/selection.json) | [Lock](trees/confirm/lock.json), [means](trees/confirm/evaluation/means.csv), [effects](trees/confirm/evaluation/analysis.json) |

The [paired effects](figures/paired.svg), [harmonic paths and latent
projections](figures/harmonic.svg) and [other physical examples](figures/transfer.svg)
are generated from committed scores and digest-checked first predictions.
The offline viewer can be regenerated after a strict refit.

## How to read a directory

* `design/index.json` lists the committed hashes and generator audits.
  Each stage has four gzip JSON objects. Development contains training
  and validation data. Banks hold ordered batches and derangements.
  Inputs contain evaluation descriptors. Reference contains the hidden
  answers used for grading. Model fitting has no need for the latter two.
* `pilot/` and `confirm/` have the same structure. `lock.json` commits
  to the design and training records. `training.json.gz` stores per-fit
  exposure, checkpoint bytes and tensor hashes, optimizer and RNG
  digests, CPU and memory use and gradient histories. `controls.json`
  records any fitted fixed controls. The registered exact procedures
  call existing analytic, numerical and symbolic tools at evaluation.
* `evaluation/inference.json` commits to raw forecast files and their
  output payloads independently of timings. `analysis.json` binds these
  to the labels, measurements and contrasts. `observations.json.gz`
  contains individual scores, missing outcomes and the full latent
  spectra. `per_seed.csv` and `means.csv` include every panel and budget.
  A snapshot with two budget labels contributes to both summaries.
* `selection.json` records the pilot-only rule's inputs and output.
  `last` always means 300 steps for a published fit. `cpu` denotes the
  fixed prefix based on first pilot medians. Measure the actual timing
  mismatch before interpreting the prefix. `control` denotes a
  supplied procedure. Units, roles and exceptional coverage are in
  the [data cards](../../DATASET_CARDS.md) and [model cards](../../MODEL_CARDS.md).

## Combined evidence

| File | Contents |
| --- | --- |
| [Summary](overview/summary.json), [stages](overview/stages.csv) | Counts, resources, six aggregate output hashes and all registered confirmation IDs |
| [Fits](overview/fits.csv) | 558 fits including pilot weights, parameter counts, exposures, first and last tensor hashes |
| [Trace](overview/gradient_trace.csv) | Primary and auxiliary norms, scaled norms and cosine at update 1 and every 10th step |
| [All effects](overview/contrasts.csv), [pairs](overview/paired.csv) | Pilot and confirmation results, signed seed differences, endpoints and coverage |
| [Costs](overview/cost.csv), [ratios](overview/overhead.csv) | Individual CPU measurements, time per presentation and paired intervals |
| [Predictive skill](overview/latent_skill.csv) | Last-target skill over persistence in B and D, with observable changes |
| [Frozen transfer](transfer/zero_update.json) | H encoders and probes applied to T with no refitting |
| [Pilot](trees/pilot_templates.json), [confirmation](trees/confirm_templates.json) | Changes across training distributions and an alternate whole-template bootstrap |
| [Polar decomposition](polar_exploratory.csv) | **Exploratory**, after scoring. Radius and direction contributions to 210 full-budget primary-panel means |
| [Frozen encoders](phase_exploratory.json.gz) | **Exploratory** [phase audit](../../JEPA_PHASE_AUDIT.md). Exact layer checks and inverse accuracy in H1 and H3, reconstruction and propagation terms in H2, all 105 final fits |

The [baseline inspection](baseline/inspection.json),
[PR #6 recount](baseline/recount.json),
[parent replay](baseline/strict_replay.json),
[historical compatibility](baseline/compatibility.json) and
[group exclusions](groups.json) have separate scopes. In particular,
a matching tensor digest says nothing about the bytes of a file
containing timing or restart information. The
[read-only auditor](../../examples/review_jepa.py) can check the public
records with NumPy and the standard library. Its raw mode does not
execute models or load checkpoint objects.

## Repetition and ordinary inference

The [installed-wheel record](validation.json) distinguishes 602 matched
prediction jobs from the 1,386 matching checkpoint weight digests.
Its [completion file](wheel_replay.json) gives coverage by stage. The
[decoded comparisons](decoded_state.json) account for the remaining
byte differences. The [export manifest](deployment.json) ties each
of 45 plain state dictionaries to its training checkpoint, ordinary
model digest and head-free inference across every panel. The primary
comparisons do not use any timing from the replay.

[Standalone verification](plain_inference.json) checks the same 135
panels in a minimal directory without training checkpoints or future
labels. The [checker](../../examples/check_jepa_backbones.py) uses only
the released inputs, plain exports and the public deployment digests.

[CPU kernel differences](cpu_kernels.json.gz) report a separate
deployment diagnostic. All 135 panels were run at three PyTorch CPU
settings on one host. The [comparison](../../examples/compare_jepa_outputs.py)
measures exact agreement and the size of any changes after inference.
It uses the original forecasts as a reference for repeatability.

[Packaging checks](packaging.json) retain the initial failures found
with a wheel and a separate source ZIP. The corrected installation ran
the [JEPA grid](packaging_replay.json) and [PR #6 grid](backward_replay.json)
again, including deliberate interruptions. These are compatibility
checks on the same CPU stack. They add no observations to the study.
