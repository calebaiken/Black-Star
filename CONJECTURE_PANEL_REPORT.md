# Five-seed conjecture discovery results

The combined neural ranker recovered **5 of 160 partition case-seed trials** and **18 of 160 conservation-law trials** within 16 raw proposals. Exact reconstruction recovered 105 and 120, respectively, covering every reachable planted target in both domains. Across S2–S4, the combined model recovered zero partition identities and seven invariants. None of the preregistered H1–H6 criteria passed. H7 was deferred. Every verified result was a synthetic rediscovery. [Registration](CONJECTURE_PANEL_PROTOCOL.md) · [First decisions](results/conjecture/panels_v2/outcome.json)

## What the benchmark measured

There were 32 distinct held-out parents per domain, four in each of S0–S7, evaluated with five common seeds. The full grammar could express 21/32 partition targets and 24/32 invariant targets. Eleven A and eight B targets were provably unreachable. Unknown reachability was zero. All 64 evaluation parents were unseen relative to the recorded exposure inventory. Each domain contained eight N1 and 24 N2 parents. Two A validation examples matched historical identities and were marked N0. No prior-art review was conducted. [Static manifest](results/conjecture/panels_v2/static.json.gz) · [Post-training manifest](results/conjecture/panels_v2/challenge.json)

The protocol, sources, profile and static cases were committed at `211e236`. The 120 checkpoint receipts, including ten untrained controls, were sealed at `e0ea5c1`. The eight S6 systems were released at `3c13080` before the first evaluation. The run recorded 8,960 separate budget sessions across the primary and validation-only arms. The same cases recur across models, seeds and budgets. [Checkpoint freeze](results/conjecture/panels_v2/fit-lock.json) · [Worker evidence hashes](results/conjecture/panels_v2/trace_index.json)

## Structural generalization and compute

Each entry gives the number of S2–S4 trials with at least one exact verification. Each column has 12 parents and five seeds, with 60 trials in total. For A, only nine of the 12 structural targets were reachable. All 12 were reachable for B.

| Method | A at 16 | B at 16 | A at 25 ms | B at 25 ms |
|---|---:|---:|---:|---:|
| A0 · exact reconstruction | 45 | 60 | 45 | 60 |
| A1 · untrained ranking | 0 | 0 | 45 | 60 |
| A2 · shuffled targets | 2 | 7 | 44 | 60 |
| A3 · symbolic view | 1 | 5 | 45 | 58 |
| A4 · numerical view | 1 | 6 | 45 | 60 |
| A5 · joint | 0 | 6 | 45 | 45 |
| A6 · alignment | 0 | 7 | 45 | 38 |
| A7 · latent prediction | 0 | 7 | 44 | 48 |
| A8 · both objectives | 0 | 7 | 44 | 57 |
| A9 · ranked support, exact coefficients | 0 | 13 | 45 | 19 |
| A10 · sampled expressions | 1 | 6 | 4 | 15 |
| Uniform enumeration | 0 | 1 | 45 | 60 |
| Shortest first | 0 | 0 | 45 | 60 |

At the raw budget, A8's conditional discovery over all reachable cases was 5/105 for A and 18/120 for B. The corresponding full-panel rates were 3.1% and 11.3%. Its structural B recoveries by seed were 1, 3, 1, 0 and 2. On the fresh S6 challenges A8 recovered zero of 20 trials per domain, while A0 recovered all 20 in each. Under the elapsed budget, uniform and shortest-first enumeration also covered all reachable structural trials. The 25 ms limit allowed far more than 16 submissions on many cases. [Full benchmark](results/conjecture/panels_v2/full_benchmark.csv) · [By split](results/conjecture/panels_v2/by_split.csv) · [Family and seed](results/conjecture/panels_v2/by_family_seed.csv)

The family-weighted A8 minus A0 effect on structural Discovery@16 was −75.0 percentage points in A and −88.3 points in B. Their family/parent bootstrap 95% intervals were [−100.0, −33.3] and [−100.0, −60.0] points. Exact family sign tests had only three independent structural families per domain. The smallest possible one-sided p-value was 0.125. All Holm-adjusted p-values were 1.0. The H2 descriptive threshold failed independently. These results quantify performance on this panel and leave substantial uncertainty about other mathematical families. [Paired effects, intervals and seed differences](results/conjecture/panels_v2/paired_contrasts.json)

## Where the proposals failed

On S7 the algebraic control produced prefix-compatible A expressions in all 20 trials. All 20 also agreed through degree 64, and cross multiplication refuted all 20. In B, its 20 grid-compatible decoys all failed the independent off-grid test. Verified first integrals were functionally dependent on their respective plants throughout the benchmark. Functional independence within a query and independence from its plant have separate columns. [Grading results](results/conjecture/panels_v2/by_split.csv)

A9 made 2,560 raw attempts per domain at K=16. In A, reconstruction produced 2,530 invalid outputs, two duplicates and 28 verifier calls. In B the counts were 2,526, four and 30. A10 repeated 161 A and 201 B expressions. These emissions occupied budget slots. At K=16, A8 scored 163,840 complete A pool entries and 92,800 B entries across the full panels. Its Brier scores were 0.411 and 0.296, and its false-discovery fractions among graded proposals with confidence at least 0.5 were 99.8% and 99.3%. [Submitted count evidence](results/conjecture/panels_v2/count_evidence.json.gz) · [Instance metrics](results/conjecture/panels_v2/instance_metrics.json.gz)

A8 had 90,076 parameters and saw 192 example presentations in each trained fit. Its median K=16 query CPU time was 12.45 ms in A and 8.08 ms in B. A0 used 0.15 and 1.66 ms. A8 had no projected CPU break-even point against A0 in any seed or domain. At the 25 ms horizon it had 57 censored A trials and 43 censored B trials out of 160 each. Mean horizon-restricted time to discovery was 18.62 ms and 14.49 ms, including the failures. Preprocessing, search, verification, training, setup and peak memory are available separately in the receipts. [Training and worker resources](results/conjecture/panels_v2/resources.json.gz) · [Amortization](results/conjecture/panels_v2/amortization.csv) · [Survival summaries](results/conjecture/panels_v2/time_to_discovery.csv)

Across S2–S4 the A8 observation embeddings had effective rank 1.83–2.95 in A and 2.23–2.92 in B. Each stratum had four observations, limiting the centered rank to three. On validation at K=16, A8 recovered 2/20 A trials and 0/20 B trials. Removing hard negatives yielded 5/20 and 4/20. Removing the complexity or novelty penalty, halving observations, and limiting the grammar to two atoms each retained the A8 counts. Permuting commutative input order produced 0/20 and 1/20. Reducing width from 32 to 16 produced 1/20 in each domain. These paired development results did not change the registered model. [Validation variants](results/conjecture/panels_v2/by_split.csv) · [Generalization gaps](results/conjecture/panels_v2/generalization.csv)

## Reproduction

The [panel protocol](CONJECTURE_PANEL_PROTOCOL.md#replay) gives the four replay commands. After a fresh run, `python -m examples.review_conjecture_panels RUN NEW_OUTPUT` checks the stored trace hashes, regrades each distinct mathematical submission against the hidden system and emits the full-benchmark and split tables. The post-run audit repeated the registered grader for 64,086 distinct case, observation and candidate combinations. It matched all 2,672,492 on-time accept/refute decisions and the recorded screen flags on 355 late calls. Late calls carry no accepted mathematical verdict. [Regrade receipt](results/conjecture/panels_v2/regrade.json)

Complete timed emission logs and model checkpoints live under the run directory. The [three-seed historical report](CONJECTURE_REPORT.md) uses its original cases, grammar and budget definition.

## Linux replay and remaining laptop qualification

PowerShell 7.4.7 replayed the complete five-seed workload on one Linux logical CPU. All 120 model tensor digests, the S6 records and the full ordered candidate-budget evidence in all 200 worker groups matched the first run. The 25 ms hit decision changed in **163 of 4,480** clock sessions, 29 in A and 134 in B. All six hypothesis decisions agreed. The first run used CPU 3 and repository tests ran on CPU 4 during part of that evaluation. The instrumented replay used CPU 0 after the test suite and regrade finished. Clock outcomes depend on available time and host conditions. [Scientific comparison](results/conjecture/panels_v2/linux_comparison.json) · [Replay evidence hashes](results/conjecture/panels_v2/linux_replay_signatures.json)

| Measured workload | Linux replay |
|---|---:|
| Fit, freeze, generate, evaluate and report | 394.46 s elapsed |
| Study process and child CPU | 391.81 s |
| Peak individual process resident memory | 473.02 MiB |
| Whole-system RAM before start | 829.08 MiB |
| Highest sampled whole-system RAM use | 1,267.86 MiB |
| OS-visible total physical RAM | 18,007.89 MiB |

System RAM was sampled 792 times at a nominal 0.5 s interval. The Linux host had more physical memory than the target laptop. The native Windows 11 run on an 8 GB machine is pending. With the CPU environment installed, run `.\examples\qualify_conjecture.ps1 -Panels` from the checkout. Open `comparison.md` in the printed directory for the local measurements and Linux differences. The full test suite passed 1,214 tests and both Ruff checks passed. [Linux resource receipt](results/conjecture/panels_v2/linux_replay.json) · [System RAM samples](results/conjecture/panels_v2/linux_memory.csv) · [Windows runner instructions](CONJECTURE_LAB.md#five-seed-panel-qualification)
