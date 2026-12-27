# Discovery evidence

[Preregistration](registration.json) and the [data commitment](registered_manifest.json.gz) precede qualification scoring. [The report](../../DISCOVERY_RESULTS.md) gives the denominators, qualification decisions and links to nine measured figures. The first smoke, pilot and qualification exports occupy separate directories. The PowerShell replay is a second run. [Linux comparison](linux_replay.json)

| Files in each profile export | Contents |
|---|---|
| configuration.json, dataset.json.gz, splits.json.gz | Effective config, source binding, reproducible mathematical systems, targets, channel availability and exact split membership |
| training_history.json.gz, checkpoints.json.gz | Loss, exposures, CPU and wall time at checkpoint boundaries, tensor digests and local checkpoint byte hashes |
| proposals.jsonl.gz | Ordered submission events per session, including signed actions and verification outcomes |
| per_instance.json.gz, per_family_seed.json.gz, per_seed.json | Verified ranks, signed and unsigned recovery, raw counts, time, memory, and grouped denominators |
| certificates.json.gz, counterexamples.json.gz, verdict_counts.json | Replayable accepted program/system pairs, measured counterexamples for sampled rejected proposals and aggregate outcomes |
| baselines.json, statistics.json | Exact, uniform and untrained comparators and applicable registered group-aware comparisons |
| resources.json | End-to-end monitoring receipts, including child processes and whole-host RAM |

The qualification directory also contains the independent regrade and selected isolated NEXUS claim checks. Full optimizer and model state are stored locally with each run in progress.sqlite. [Instructions for generating a fresh archive](../../DISCOVERY_REPRODUCTION.md)
