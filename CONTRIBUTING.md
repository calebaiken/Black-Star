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

Local CPU CI equivalents use Python 3.12, NumPy, PyTorch 2.16.0+cpu, SymPy
1.14.0, pytest 9.2.0 and Ruff 0.17.8. No external credentials are required.
