# Working on Black Star

Use the repository root for example commands. Keep CPU defaults practical for an 8 GB laptop. Add dependencies to pyproject.toml and isolate optional accelerators from CPU tests.

## Changes and verification

- State tensor shapes, unit conventions, and physical assumptions where they affect correctness.
- For new dynamics, check signs, coordinate order, initial conditions and applicable symmetries against an analytic limit or a converged reference. Distinguish continuous invariants from numerical drift.
- For model changes, test gradients and checkpoint compatibility. Version the tokenizer if the mapping from text to IDs changes.
- Run `python -m pytest -q`, `python -m ruff check .` and `python -m ruff format --check .`. For training changes, run the affected example and reload its checkpoint. Report any checks you could not run.

## Research records

Keep training rows separate from evaluation. Record seeds, data partition, training budget, reference solver and metrics. Compare equal budgets where practical and name important differences. Preserve prior runs when adding comparisons. Identify exploratory checks added after looking at the results.

Keep weights and transient logs under `runs/`. Commit compact measurement records with reproduction instructions. Never execute expressions emitted by a model. Treat unsupported syntax as inconclusive and distinguish dimensional consistency from equality.

## Verification

For new scientific claims, record the domain, assumptions, units and proof obligations.
Add a counterexample and an independently motivated positive case. Keep legacy
comparators stable. Freeze development and final splits before tuning, commit
evaluation logic before scoring, and retain the first results. For externally
supplied JSON use the isolated NEXUS v2 verifier. Keep valid but unsupported
requests distinct from malformed protocol messages and incorrect claims.

## Transfer and benchmark maintenance

- Start with [the experiment index](EXPERIMENTS.md), [project state](PROJECT_STATE.json)
  and [reproduction commands](REPRODUCIBILITY.md). Use the research extra for
  adaptive references. All registered training and smoke paths run on CPU.
- Preserve ordered dataset commitments, released keys, first scores and
  protocol revisions. The released splits are public regression cases. Use new
  keys and structures for new generalization claims. Keep diagnostic variants
  out of the primary sample count.
- Keep reference labels out of inference. Record supplied operations, supervision
  and solver calls for each condition. Test paired initialization, exposure,
  token budgets, failed parses, abstentions and sample counts alongside scores.
- Separate identical file bytes, identical model tensors, same-code reruns
  and independent numerical controls. For numerical changes check signs,
  units, scale transformations, applicable symmetries and reference convergence.
  Avoid full sweeps in CI. Store new raw predictions, weights and logs beneath
  a fresh `runs/` directory.
