# Composition 1 · evidence guide

**Start with the [34 confirmation contrasts and their pilots](overview/contrasts.csv).**
Each row is one preregistered difference. Columns after the seed list
give the per-seed differences in that order. The interval is for the
paired difference. Direction met is the preregistered sign of the
observed mean. A zero difference does not meet a directional prediction.
For interpretation see the [full report](../../COMPOSITION_REPORT.md),
[protocol](../../COMPOSITION_PROTOCOL.md) and [assumptions](../../COMPOSITION_ARCHITECTURE.md).

[Original branch audit](baseline.json) · [Scope totals](overview/summary.json) ·
[Per-stage compute and recovery](overview/resources.csv) ·
[Commands](../../COMPOSITION_REPRODUCTION.md)

[Local validation](validation.json) covers the baseline comparison,
the installed-wheel check and the full suite. The [wheel replay](wheel_replay.json)
is an additional same-stack run of `examples.replay_composition`
with `--stage both --exercise-restart --strict`. Its peak memory and
timing reflect one continuous process. Study-specific `repeat.json`
files describe the first same-code reruns from archived revisions.

| Study | Frozen data and banks | Pilot | Confirmation | Repeat |
| --- | --- | --- | --- | --- |
| A · expressions, order and arithmetic | [Design](algebra/design/index.json) | [9 contrasts](algebra/pilot/evaluation/analysis.json) | [9 contrasts](algebra/confirm/evaluation/analysis.json) | [136 fits](algebra/repeat.json) |
| B · potentials, clocks and graphs | [Design](physics/design/index.json) | [11 contrasts](physics/pilot/evaluation/analysis.json) | [11 contrasts](physics/confirm/evaluation/analysis.json) | [208 fits](physics/repeat.json) |
| C · S¹ and S² | [Design](manifold/design/index.json) | [2 contrasts](manifold/pilot/analysis.json) | [2 contrasts](manifold/confirm/analysis.json) | [960 paths](manifold/repeat.json) |
| D · bounded proof search | [Design](proof/design/index.json) | [3 contrasts](proof/pilot/evaluation/analysis.json) | [3 contrasts](proof/confirm/evaluation/analysis.json) | [8 fits](proof/repeat.json) |
| E · power location | [Design](locality/design/index.json) | [4 contrasts](locality/pilot/evaluation/analysis.json) | [4 contrasts](locality/confirm/evaluation/analysis.json) | [24 fits](locality/repeat.json) |
| F · restoring coefficients | [Design](restoring/design/index.json) | [5 contrasts](restoring/pilot/evaluation/analysis.json) | [5 contrasts](restoring/confirm/evaluation/analysis.json) | [32 fits](restoring/repeat.json) |

## Read one study

1. Check `configs/composition_<study>.json` and its digest in
   `design/index.json`. Each study has a disjoint smoke, pilot and
   confirmation population. C stores stage starts and controls together.
   All other studies separate development, fixed training batches and
   test labels. The pilot and confirmation share structural choices
   where the protocol says so. Prior holdouts enter only the exclusion
   checks. A's [historical exclusion keys](algebra/prior.json.gz)
   are included. Recreating those keys from scratch requires the prior
   Academy evidence directories and [this extraction script](../../examples/composition_history.py).
2. Inspect `pilot` and `confirm`. In fitted studies `training.json.gz`
   contains one entry per fit, including initialization, parameter count,
   budget, label count, validation curve, RNG and optimizer digests and
   both tensor and file hashes. `lock.json` commits to these entries and
   `controls.json`. B and F additionally lock the confirmation CPU
   prefixes in [B pilot](physics/pilot/budget.json) and [F pilot](restoring/pilot/budget.json).
   Label counts are task-specific. Tags, answer tokens, coordinates,
   scalar targets and teacher choices have different meanings.
3. `evaluation/inference.json` records raw job digests and times.
   `evaluation/analysis.json` commits to that evidence and reports the
   primary comparisons. `sensitivity`, when present, uses different
   budget prefixes on the same data. In C read `analysis.json` and
   `paths.csv` directly in the stage directory.
4. Compare `repeat.json` to the original lock. The repeat restarts the
   first seed in each stage and each fitted condition. File equality is
   stricter than tensor equality. Timing can change full checkpoint
   bytes. C compares state arrays and scores with per-path times removed.

## Inspect errors and controls

* A keeps [counts including failures](algebra/confirm/evaluation/outcomes.json.gz),
  [per-group primary values](algebra/confirm/evaluation/primary.json.gz),
  [arithmetic errors and margins](algebra/confirm/evaluation/arithmetic.csv),
  [syntax interventions](algebra/confirm/evaluation/reader_means.csv),
  [practice and forgetting](algebra/confirm/evaluation/retention.csv)
  and [off-task outcomes](algebra/confirm/evaluation/scope.json.gz).
* B has [individual seeds](physics/confirm/evaluation/per_seed.csv),
  [costs](physics/confirm/evaluation/budgets.csv), [transformations](physics/confirm/evaluation/symmetry.csv)
  and [selected escape witnesses](physics/confirm/evaluation/witnesses.json).
  B and F store reduced metrics for every path in `trajectories.json.gz`.
  Count an aliased snapshot once even when it serves multiple budgets.
* C keeps the [failed pre-score refinement](manifold/refinement.json)
  and [per-path checks](manifold/confirm/paths.csv).
* D publishes [attempts](proof/confirm/evaluation/attempts.csv),
  [complete proof traces](proof/confirm/evaluation/traces.json.gz) and
  [per-family outcomes](proof/confirm/evaluation/per_family.csv).
* E reports [both switches and each operand](locality/confirm/evaluation/per_seed.csv)
  and [trial-level judgments](locality/confirm/evaluation/trials.json.gz).
  F compares [pair signs, virial and physical errors](restoring/confirm/evaluation/per_seed.csv)
  and [costs](restoring/confirm/evaluation/budgets.csv).

JSON content hashes use sorted keys, ASCII escapes, compact separators
and UTF-8. File digests use the original bytes. `.json.gz` files contain
gzip-compressed JSON. Reference arrays in B, C and F store shaped
little-endian binary64 data. The first raw files are outside Git.
Use `python -m examples.review_composition` for the public recount or
add `--archive runs/composition` in a checkout with the original raw files.
