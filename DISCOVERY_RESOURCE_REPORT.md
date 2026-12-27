# CPU and memory qualification

All measurements below are Linux runs. Native Windows 11 execution on the target 8 GB laptop remains pending. The new qualification run used two logical CPUs on an Intel Xeon Platinum 8573C with 18,007.89 MiB OS-visible RAM. Model and optimizer work ran on CPU. A separate PowerShell-on-Linux replay rebuilt all weights and repeated evaluation. [Environment and dependency versions](results/discovery/environment.json)

| New workload | Fits | Sessions | Elapsed s | Sampled tree CPU s | Peak individual MiB | Peak tree RSS MiB | Peak host used MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Smoke | 2 | 24 | 8.55 | 12.37 | 319.38 | 828.12 | 1,316.46 |
| Pilot, both domains | 6 | 216 | 11.04 | 14.68 | 320.38 | 829.50 | 1,523.63 |
| Five-seed qualification | 60 | 1,870 | 121.52 | 213.30 | 321.13 | 830.44 | 1,364.69 |
| PowerShell qualification replay | 60 | 1,870 | 100.70 | 169.36 | 321.37 | 830.80 | 1,902.21 |

The replay matched all 1,200 recorded training-segment tensor digests and every ordered proposal and mathematical verdict in all 1,870 sessions. Source, configuration and manifest bindings matched. The regression suite ran on another CPU during part of this replay. Changes in background load contribute to host RAM and elapsed differences. The smoke replay also resumed a completed run with the same 24 scientific sessions. [Qualification measurements](results/discovery/qualification/resources.json) · [Linux replay and differences](results/discovery/linux_replay.json) · [Smoke resume](results/discovery/smoke_resume.json)

The profile monitor samples the CLI, study process and descendants every 50 ms. The individual maximum is the largest observed process RSS, with the Windows OS peak working-set counter when available. The tree value is a simultaneous sum of resident sets and can count shared pages more than once. Host use is physical total minus available and includes all applications. Sub-sample peaks and short-lived processes may be missed. CPU sums the last observed user/kernel counters for each process identity and can exceed elapsed time with two threads. The monitored interval begins before spawning the study worker, after the CLI imports. The older panel harness uses different scopes and polling frequency. Its 391.81 CPU seconds, 394.46 elapsed seconds and 473.02 MiB peak individual memory are a separate measurement. [Earlier panel replay](CONJECTURE_PANEL_REPORT.md#linux-replay-and-remaining-laptop-qualification)

## Costs inside the new run

The qualification model had 20,278 parameters. Across 60 fits the training-segment CPU counters totaled 179.61 seconds. A fit used 2.31–5.42 CPU seconds, median 2.80 seconds, under the common 180-second cap. Across all evaluation sessions, candidate generation consumed 1.06 wall seconds and the mathematical worker spent 4.04 wall seconds grading or reconstructing, including 3.97 CPU seconds. The slowest bounded mathematical batch took 11.77 ms. Process startup, IPC, persistence, stage transitions and reporting have different scopes. These counters should not be added to the end-to-end measurement. The full local qualification working directory occupied about 45.8 MiB. The post-query memory plot uses samples of trainer plus grader RSS classified by planted support size. [Training history](results/discovery/qualification/training_history.json.gz) · [Per-query costs](results/discovery/qualification/per_instance.json.gz) · [Memory figure](results/discovery/figures/memory-complexity.png)

## Configured ceilings and expectations

These values are settings, not laptop measurements. Default execution uses two CPU threads, zero DataLoader workers, batch 16 and one symbolic worker. A 2,560 MiB aggregate RSS guard leaves room for Windows and other applications on an 8 GB device. A smaller ceiling can be supplied in MiB. The supervisor can terminate the process tree at the next sample. It is a sampled operating guard, not a guarantee that memory never transiently crosses the threshold.

| Profile | Seeds | Updates per fit | Presentations per fit | Width | Raw cap | Invocation ceiling |
|---|---:|---:|---:|---:|---:|---:|
| Smoke | 1 | 8 | 128 | 32 | 16 | 120 s |
| Pilot | 3 | 128 | 2,048 | 64 | 64 | 2,700 s |
| Qualification | 5 | 640 | 10,240 | 64 | 256 | 43,200 s |
| Extended, explicit | 5 | 1,024 | 16,384 | 64 | 512 | 43,200 s |

The compact grammar and reuse of 64 distinct input identities per fit kept pilot and qualification substantially shorter on this host than the planning windows. The extended profile was configuration-tested; a full extended search was not run.

The default symbolic budget is three seconds per warm query batch, 256 expression nodes, degree 192 and 512 bits. The kernel bounds sparse field support, coefficient growth, the integer Lie matrix and its minors before nullspace reconstruction. The formal-series prefix is capped and products are finite. A worker that does not return by deadline is terminated and joined. The total cache setting is 2,048 bank/grammar entries with at most 1,024 ranked words in a domain. No full symbolic expansion of arbitrary generated text is used. External verification adds NEXUS's own syntax, byte and proof limits. Cold worker startup is subject to the outer invocation ceiling.

On Windows, begin with smoke, then the three-seed pilot. Use the default two threads and inspect the sampled host and tree metrics before qualification. Use `--resume` after a timeout with the same scientific settings. Actions and model state are deterministic in the tested environment. Measured times, platform kernels and timed outcomes can vary. [PowerShell commands](DISCOVERY_REPRODUCTION.md)
