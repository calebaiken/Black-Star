# Reproducing the discovery studies

Use the research branch in a local checkout. The old panel commands and receipts are preserved. New profile commands work from the repository root and require a writable local run directory. All computation is local. The reference Linux environment used Python 3.12 and CPU PyTorch. For native Windows PowerShell, create the environment once.

```powershell
git switch research/mathematical-conjecture-discovery
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -e '.[dev,research]'
```

## New results

The following commands reproduce all three measured profiles. Each path should initially be absent. The pilot executes both target-only experiments. Qualification executes C1–C8 in both applicable directions. The installed wheel also includes the profiles and exclusion inventory. The export and plotting helpers live in the checkout.

```powershell
& $py -m blackstar discovery smoke --output runs/discovery/my-smoke
& $py -m blackstar discovery pilot --experiment both --output runs/discovery/my-pilot
& $py -m blackstar discovery qualification --experiment transfer --threads 2 --memory-limit 2560 --output runs/discovery/my-qualification
& $py -m blackstar discovery audit --manifest runs/discovery/my-qualification/manifest.json --output runs/discovery/audit
& $py -m blackstar discovery report --run runs/discovery/my-qualification
& $py -m examples.archive_discovery runs/discovery/my-smoke runs/discovery/export-smoke
& $py -m examples.archive_discovery runs/discovery/my-pilot runs/discovery/export-pilot
& $py -m examples.archive_discovery runs/discovery/my-qualification runs/discovery/export-qualification
& $py -m examples.regrade_discovery runs/discovery/export-qualification runs/discovery/export-qualification/regrade.json
& $py -m examples.plot_discovery runs/discovery/export-qualification runs/discovery/figures
```

The report command reads committed sessions and can run against a partial study. Each fit checkpoints model tensors, Adam moments and step at most every 32 updates and at the phase boundary. Database transactions commit each training segment and each evaluation session. A killed segment is recomputed from the previous complete checkpoint. Rerun the original command with `--resume` and the same scientific settings. Runtime and memory ceilings can be changed between invocations.

```powershell
& $py -m blackstar discovery qualification --experiment transfer --resume --max-runtime 43200 --memory-limit 2560 --output runs/discovery/my-qualification
```

To run separate phases for one domain, use this sequence. Replace `partitions` throughout with `invariants` for B. Generation commits both banks because domain transfer uses a common manifest. The experiment selector on train and benchmark determines the fits. Explicit seeds override the profile seed list and create a different study.

```powershell
$cfg = 'configs/discovery/pilot.json'
$run = 'runs/discovery/staged-a'
& $py -m blackstar discovery generate --experiment partitions --config $cfg --output $run
& $py -m blackstar discovery train --experiment partitions --config $cfg --output $run
& $py -m blackstar discovery benchmark --experiment partitions --config $cfg --output $run
& $py -m blackstar discovery report --run $run
& $py -m blackstar discovery extended --experiment transfer --dry-run
```

Inspect the effective settings with `--dry-run`. Overrides include `--profile`, `--seed`, `--candidate-budget`, `--threads`, `--memory-limit` (MiB) and `--max-runtime` (elapsed seconds per invocation). A run refuses incompatible config or source bindings on resume. Extended execution requires selecting that profile explicitly. A normal invocation never escalates to it.

## Independent verification and regression

External claim files use NEXUS v2 algebraic identity requests. Discovery bounds both sides and delegates to the isolated verifier. Use `examples.discovery_claim` to construct an equivalent NEXUS request for a particular emitted word against the validated manifest. The arguments after the output path are signed atom indices. The following PowerShell selects an actual certificate from the local archive.

```powershell
& $py -m blackstar discovery verify --candidate configs/discovery/partition-candidate.json
& $py -m blackstar discovery verify --candidate configs/discovery/energy-candidate.json
$cert = (& $py -c "import gzip,json; print(json.dumps(json.load(gzip.open('runs/discovery/export-qualification/certificates.json.gz'))[0]))") | ConvertFrom-Json
$atoms = @($cert.signed_actions)
& $py -m examples.discovery_claim runs/discovery/my-qualification/manifest.json $cert.parent runs/discovery/one-claim.json @atoms
& $py -m blackstar discovery verify --candidate runs/discovery/one-claim.json
& $py -m pytest -q
& $py -m ruff check .
& $py -m ruff format --check .
```

For the original three-seed study and its later five-seed S0–S7 research panels, run the existing qualification harnesses. Their `comparison.md` and JSON reports compare the native machine against the corresponding Linux replay. The older scripts use their original single-core settings.

```powershell
.\examples\qualify_conjecture.ps1 -Python $py
.\examples\qualify_conjecture.ps1 -Python $py -Panels
```

[Original three-seed instructions](CONJECTURE_LAB.md) · [Five-seed statistical replay](CONJECTURE_PANEL_PROTOCOL.md#replay) · [Resource measurement definitions](DISCOVERY_RESOURCE_REPORT.md)


## Compare the laptop with the new Linux replay

After the five-seed run, this command compares all training segment digests, ordered proposals, verdicts, CPU seconds and sampled individual/tree/host memory against the committed scientific evidence and Linux resource baseline. The output file must be new.

```powershell
& $py -m examples.compare_discovery runs/discovery/my-qualification results/discovery/qualification runs/discovery/my-qualification-comparison.json
```

The archive includes per-profile manifests, checkpoint metadata, training history, proposal logs, exact certificates, counterexamples, per-instance/seed/family results and uncertainty estimates. The full working checkpoints remain under the run directory. Reproducing the historical S0–S7 family/seed analysis uses its registered environment and harness, separately from these profiles. The independent sparse-field reference in `examples.regrade_discovery` differentiates actual monomials with SymPy. The standalone claim exporter verifies divisibility by the known polynomial speed before cancelling it on both sides of the Lie equality.

Regenerate the isolated verifier sample and the cross-platform comparison with the following commands. The four isolated requests use a 15-second cold-start deadline and keep unsupported outcomes. The Linux reference environment, package versions and affinity are recorded in [environment.json](results/discovery/environment.json). For a byte-level audit of the established exposure inventory, take the union of `historical_targets()` and every target ID and ancestor in the v2 static and challenge manifests.

```powershell
& $py -m examples.discovery_claim runs/discovery/export-qualification --samples runs/discovery/export-qualification/isolated_claims.json
& $py -m blackstar discovery smoke --output runs/discovery/smoke-replay
& $py -m blackstar discovery smoke --output runs/discovery/smoke-replay --resume
& $py -m examples.compare_discovery runs/discovery/smoke-replay results/discovery/smoke runs/discovery/smoke-resume-comparison.json
```
