# Contributing

Read [AGENTS.md](AGENTS.md) first. Install the CPU environment as described
in [README.md](README.md). From the checkout root run

```powershell
python -m pip check
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m blackstar train configs/quick.json runs/quick
python -m blackstar evaluate runs/quick/small-mixed-7/last.pt
```

Choose another output path for a new experiment. Run `--resume` only when
recovering the same configuration. Store trusted checkpoints and raw logs under
runs/. Preserve previous experiments, including failed hypotheses. Record seeds,
input units, solver tolerances, data hashes, task exposure and information given
to each method. Document any test choices made after looking at the data.
Use strict tensor shape checks, independent reference or refinement tests, and
adversarial examples. Never execute generated expressions. Version any changes
to public data, token IDs or inference contracts.

Install the dev and research extras for the full suite. See
[CPU reproduction](REPRODUCIBILITY.md) for the measured versions, integrity
checks and small mechanical and field runs. No external credentials are
required. CPU CI exercises all three public verification splits. Large
training sweeps are separate from CI.
