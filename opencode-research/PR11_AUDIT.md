# PR 11 scientific audit

[Reviewed revision](https://github.com/calebaiken/Black-Star/commit/25c2b600634836a4c07dc1dcc668ffb68204705d) · [Base](https://github.com/calebaiken/Black-Star/commit/f0c64caeff799dd39bf9781b1689ef0a298d783e) · [OpenCode evaluation code](https://github.com/calebaiken/Black-Star/commit/ffd5cd150bb0c5170c026b0d49e8bac98bddfcbc)

**The original component grades are invalid.** The independent regrade supports the symbolic controls. There is no demonstrated advantage for the learned selector. Three exact training inputs recur in the test split. Treat these runs as public regression evidence. The benchmark asks the engine to reach a supplied target and replay a certificate. It does not measure prediction of an unseen answer.

## Baseline

The PR ref and branch both pointed to the reported revision. I reviewed the 40-file change against the base, including the frozen inputs, prior reports, runners, tests and compact outputs. A separate worktree isolated this audit. No subsequent patch was present.

[Original CI job](https://github.com/calebaiken/Black-Star/actions/runs/53059533967/job/164300869753) stopped at Ruff step 7. Downstream checks were skipped. Local baseline lint reproduced I001 and C408 and the formatter flagged the same file. The 19 original OpenCode tests passed. On Linux the original CPU suite gave 1,243 passes and 11 disk-preflight failures (385.83 s wall, 380.71 CPU s, 1,223.93 MiB peak tree RSS). All 18 tests in both affected files passed with a larger temporary filesystem, including all 11 failures. The existing 2 GiB disk requirement was unchanged. Historical Windows failures in [the original qualification](https://github.com/calebaiken/Black-Star/blob/25c2b600634836a4c07dc1dcc668ffb68204705d/opencode-research/RESOURCE_QUALIFICATION.md) are separate from this Linux baseline.

## Interpretation

* **Data and supervision.** The named groups are disjoint. However, `scaled` and `scaled_three` have identical generators. Test IDs ending in 000, 002 and 003 reuse training coefficients 3, 5 and 2. ID 001 uses 6. We kept all four in the primary sample and excluded the template only in a separate exploratory summary. The comparison masks literal coefficients while retaining names, integer powers, substitutions and assumptions. It cannot rule out other algebraic or renamed equivalents.
* **Information available at inference.** Test and physics tasks carry the goal and allowed operations. The heuristic and RankNet use goal features, including an exact target match. The engine does not consult the intended trace. Macros come from verified train traces with dev elimination. RankNet trains on train decisions and selects an epoch on dev. Memory holds training rule sequences. The ladder fits its logistic model on train failures only. Supplied goals and primitives make these guided searches.
* **Historical protocol discrepancies.** The two specifications describe removal order differently. The original code chooses the best dev objective then the lexicographically last tied name. We kept that implementation, task-ID-derived random ordering and the search budget unchanged. The budget counts uncached primitive checks including plans. Replay runs outside that cap. The new CSV records replay calls, steps, goal checks and CPU time separately. Elapsed time also reflects parsing, generation, cache warmth and ordering. No CPU-matched superiority follows.
* **Uncertainty.** Percentile intervals resample paired task IDs 2,000 times with seed 0. Instances within a template are dependent. These intervals describe this panel and may understate uncertainty across families. Reversing a macro can leave a useful sequence. Shuffling memory preserves the plan distribution, and can leave some plans unchanged. Neither control guarantees an invalid proof.

## Reproduction results

[Original panel](results/confirm/results.json) · [First corrected confirmation](results/audit-ffd5cd1/confirm/results.json) · [Task CSV](results/audit-ffd5cd1/confirm/task_results.csv) · [Corrected pilot](results/audit-ffd5cd1/pilot/results.json) · [Independent math regrade](../results/v05/BENCHMARK_PROGRESS.md)

All 876 confirmation rows and 504 pilot rows reproduced the original common CSV fields other than elapsed time. Independent regrouping checked denominators, reasons, search counts, paired wins and intervals. The largest difference in recorded selector training losses across platforms was below 4×10⁻⁹. STOP weights differed by at most 2.78×10⁻¹⁷. Neither difference changed a decision. Timings are machine-specific. Prior Windows numbers do not include comparable CPU and shutdown measurements.

| Search | Algebra solved, before → after | Physics solved, before → after | Physics mean search checks | Physics CPU s, 33 tasks |
|---|---:|---:|---:|---:|
| Best-first | 40 → 40 | 29 → 29 | 49.97 | 12.24 |
| Best-first with macros | 40 → 40 | 33 → 33 | 4.24 | 1.68 |
| Best-first with reversed macros | 40 → 40 | 29 → 29 | 51.88 | 17.68 |
| Learned DFS | 40 → 40 | 28 → 28 | 27.27 | 15.55 |
| Catalog DFS | 40 → 40 | 28 → 28 | 34.36 | 11.13 |
| Catalog DFS with macros | 36 → 36 | 33 → 33 | 3.67 | 1.31 |

* **MIR and replay.** Both runs matched 69/69 expected statuses. All 80 corrupted steps and 40 false conclusions were rejected. All 40 recovery cases replayed a supplied good plan after a bad plan. This is a limited corruption test. The result does not establish automatic error diagnosis.
* **Macros and physics.** Five macros survived dev retention. Best-first mean search calls fell by 4.40 on algebra (paired 95% interval −5.325 to −3.475) and 45.73 on physics (−74.94 to −22.24). Catalog DFS lost four algebra cases with macros. All 21 solved nonzero physics targets rejected both sign and scale changes and all 21 negated proofs failed. The other 12 targets were zero. These probes test sensitivity to symbolic perturbations. Physical parameter identification from noisy observations remains untested.
* **Learned selector and STOP.** RankNet used 144 training and 51 dev decisions with seed 7. Its 94.12% dev rank accuracy did not yield a solve-rate advantage. All 19 STOP training labels were positive. The learned and always-continue strategies tied at 69/73 in primitive mode with 58 true and four false continuations. No learned stopping advantage is supported.
* **Memory.** All three modes solved 25/25 fresh instances of training shapes. Mean checks were 4.52 empty, 2.28 structural and 3.48 shuffled. Structural minus empty was −2.24 (−3.04 to −1.52). These data support search savings under this policy. They do not establish incremental benefit on top of RankNet.
* **Exploratory leakage check.** The first corrected run masked numeric literals in sources and substitutions but kept literal exclusions, flagging five test rows. [The expanded audit](https://github.com/calebaiken/Black-Star/commit/40e90b9d0f8b1a6aaa6d1af6ac65bb57e8e9dc06) masks numbers in exclusions too. It flags three dev rows and seven test rows, including three mixed-numerator fraction cases. None of the physics rows matched. The fourth fraction case has only one distinct pole. On the remaining 33 test rows best-first and learned DFS both solved 33. Mean checks were 8.61 for best-first, 3.85 with macros, 5.64 with structural memory and 7.79 with shuffled memory. Excluding both entire suspect groups left 32/32 for both selectors and 28/32 for catalog DFS with macros. This retrospective exclusion cannot undo dev exposure or certify novelty.

## Resources and verification

Linux x86-64, Python 3.12.14, CPU Torch 2.16.0, SymPy 1.14.0. Each run used at most two compute threads. The outside supervisor sampled the process tree every 25 ms, capped RSS at 2,560 MiB and limited wall time to one hour. The worker also sampled at task boundaries with a 2,400 MiB abort threshold. Peaks are sampled maxima. CPU includes child usage and supervision. One worker ran at a time.

| Run | Wall s | CPU s | Peak MiB | Outcome |
|---|---:|---:|---:|---|
| First stricter pilot at 041a4d3 | 214.50 | 220.97 | 352.94 | Stopped on unresolved corruption |
| Pilot at ffd5cd1 | 200.91 | 212.02 | 363.86 | Complete |
| Confirmation at ffd5cd1 | 363.87 | 382.21 | 368.95 | Complete |
| Five coverage draws at 40e90b9 | 32.60 | 32.51 | 290.89 | Complete |
| Released coverage at 40e90b9 | 10.75 | 10.70 | 283.19 | Complete |

The regenerated frozen tasks were byte-identical on Linux. The Windows SHA-256 corresponds to CRLF serialization. Verification on the corrected code included Ruff, formatting, the operator audit (zero differences), dependency checks, 93 targeted tests, tiny decoder training and reload, quick train/evaluate/inspect/request, 35 geometry smoke fits and lock, and wheel imports and checks outside the repository. Quick training produced 10 invalid outputs in 10 attempts. Its purpose was execution and checkpoint compatibility. Windows 11 qualification and full neural training remain outstanding.

From the repository root with the research and dev extras installed, choose fresh output paths. Logs, weights and caches stay under `runs/`. The retained first audit outputs predate the expanded overlap check and lossless `Rational(p,q)` serialization. Keep those differences separate from primary outcomes.

```sh
python scripts/run_opencode.py --stage prepare --frozen runs/rebuilt.json
python scripts/run_opencode.py --stage pilot --outdir runs/recheck-pilot --force
python scripts/run_opencode.py --stage confirm --outdir runs/recheck-confirm --force
python -m scripts.math_coverage --output runs/coverage.json
python -m scripts.math_coverage --released --output runs/released.json
python -m pytest -q
```

Next, freeze new generator-disjoint groups before selecting any model, resample by group, and evaluate a separate task with hidden targets. Compare full CPU budgets and give STOP both successful and unsuccessful continuations. Repeat the native Windows shutdown and wheel tests before laptop qualification.

## Defects and reproductions

Locations below refer to [the reviewed head](https://github.com/calebaiken/Black-Star/tree/25c2b600634836a4c07dc1dcc668ffb68204705d). Paths start at `blackstar/` unless otherwise indicated. The reproductions are regression cases, including boundary cases that did not arise in the frozen data.

| Severity | Original location | Reproduction and correction |
|---|---|---|
| Critical | Root `scripts/math_coverage.py:35–61` | For `diff x**2`, predicting `1` earned both components and exact credit. The old code also indexed empty series, counted malformed text as parsed and truncated batches. Compare independent `row.answer` with each prediction, require equal lengths, and report four exclusive outcomes plus nonzero-reference component denominators. The original code failed the wrong-answer assertion with `1 == 0`. |
| High | Root `scripts/math_coverage.py:73`, `generalization/inference.py:116–132`, `results/v05/h_exact_scores.json` | The exact-field path was called E, two extra methods leaked into the locked score loop, and a historical summary omitted 180 missing outputs. Name the standalone control explicitly, opt into extra methods and fingerprint both diagnostic and released panels. [Math regrade](../results/v05/BENCHMARK_PROGRESS.md) |
| High | `skills/tasks.py:415–426` generators for `scaled` and `scaled_three`, `skills/experiments.py:207–218` | Three train/test pairs have identical inputs including substitutions. A fourth matches after masking numeric literals. Preserve the locked sample, detect exact/template reuse independently of labels, reject duplicate IDs and split-crossing groups, and show a separate sensitivity analysis. |
| High | `mir/guards.py:128–165,296–337,481–512` | With positive x,y the old sign sum forced x−y to zero and proved x−y+1 nonzero even at x=1,y=2. Opposite signs now allow all signs. Require finite nonzero ratios and leave numerically ambiguous near-zero inequalities unresolved. |
| High | `mir/nodes.py:222–242`, `skills/tasks.py:175–179` | Replay read a negative base squared as −4 and a divisor of one half as division twice. Group bases and fractions, and compare a generated target with its reparsed node. |
| High | `skills/verify.py:57,150–175,193–222` | A certificate could substitute x=2 into x or select its own derivative variable. Bind required operations to the problem, check the original and substituted domains, reject manifestly impossible added guards, and reconstruct substitutions independently of the executor. |
| High | `mir/equiv.py:177–229`, `skills/experiments.py:800–811,1024–1030` | The adversarial checks credited unresolved comparisons. The first revised pilot stopped at step 2 of a corrupted collection. After cancellation, even 0 versus 987654321 had no witness under w≠0. Include symbols and poles from exclusions, vary leading coordinates and require actual mismatches. Errors and inconclusive verdicts stop the block. |
| High | `generalization/multiterm.py:192–232,306–320,371–448,521–576` | Repeated prompts crossed splits, two failed parses could match, a stray separator could hide text, context was fixed at 96, stage 1 had no data and stages reinitialized. Keep test rows, drop exact overlaps from fitting/dev, account for skipped training data, use the configured stop token/context, reject invalid references and carry best weights between populated stages. These fixes change the exploratory training path. |
| High | `skills/experiments.py:102–120,1380–1437` and PowerShell launcher | An inaccessible process read as zero RSS and immediate exit bypassed normal interpreter shutdown. Abort on monitor failure, enforce bounds and supervise the worker through shutdown with a wall timeout, tree sampling and nonzero failure exits. The historical Windows shutdown fault remains unqualified. |
| Medium | `skills/experiments.py:134,162–207,1132–1138,1321–1327` | Reusing an output basename could reuse unrelated checkpoints. Changed code or altered payloads could pass the old metadata test. Bind cache entries to path, code, runtime, weights, inputs and payload digest. Check frozen bytes modulo CRLF and config before confirm. Refuse to overwrite completed outputs or an existing frozen file. |
| Medium | `skills/benchmark.py:66–103,124–222,344,384,452`, `skills/experiments.py:738` | Pairing discarded unmatched and duplicate IDs. Gate dot products truncated. MIR timing included a comparator. Acceptance accuracy was hard-coded. Validate dimensions and pairs, time each evaluator separately, and report verified coverage without an invented accuracy. |
| Medium | `skills/memory.py:138–183`, `skills/policy.py:278` | Shuffled IDs defeated self-exclusion. Track both signature and plan origins. Empty dev data previously reported training accuracy as dev accuracy. Fail on empty training or validation. |
| Medium | `skills/engine.py:141–156,417–457` | The string macro parser split inside rule names such as `factor_common`. Resolve complete primitive names. Count structural goal checks, report replay work and CPU separately, and require successful replay for plan credit. |
| Medium | Root `pyproject.toml:17`, `tests/test_opencode_mir.py:126`, `tests/test_opencode_skills.py:217` | Wheel manifest omitted both packages. Include them and replace boolean tautology and self-equality with an expected result and a finiteness check. |

The [frozen-target test](../tests/test_opencode_targets.py) uses a restricted AST and first-order dual numbers for all 158 rows. It checks the source, assigned operation and target without the MIR parser, action generator, replay implementation or SymPy differentiation. It shares SymPy algebra for exact simplification. Replay establishes semantic equality of pure rewrites. It does not identify the unique syntactic rule or establish a physical interpretation. Guard inference is incomplete. The finite corpus cannot establish general soundness.
