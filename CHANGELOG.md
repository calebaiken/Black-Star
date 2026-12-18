# 0.4.0 · Verification

* Rechecked the five Dynamics studies and compared seven trajectory families
  with separately implemented adaptive references. Preserved historical records.
* Added SENTINEL v3 with bounded typed expressions, guarded derivations, complete
  solution sets, explicit incomplete and conditional outcomes, physical balances,
  differential checks and resource-limited local dispatch.
* Published a [paired challenge](VERIFICATION.md), score breakdowns, hashes,
  first held-out results and follow-up regressions.
* Added NEXUS v2 schemas, capability discovery, provenance and checkpoint
  metadata. Legacy dispatch, presets, tokenizer and training formats remain.
* Extended CPU CI with challenge integrity, an isolated CLI check and wheel build.
* Corrected simultaneous exclusions, dependency and boundary checks, and
  low-order convergence screening. Added a 1,088-case structural stress test.
* Guarded integration constants against implicit dependencies and improved
  convergence screening for subnormal, borderline and rescaled inputs.
  Added all three frozen verification splits to the CPU regression suite.
* Scaled the residual resolution margin and added a check for a nontrivial differential
  operator after combining like derivatives. The three challenge replays retained
  their original outcomes and subgroup scores.
* Checked 7,458 integer solution lists by finite enumeration and added support
  for factored radicals with explicit substitution into the initial equation.

# 0.3.0 · Dynamics

The v0.2 implementation and its five measurement records remain available.
See [RESEARCH.md](RESEARCH.md) for results and limitations.

| Implementation commit | Scope |
| --- | --- |
| ba73769 | Resumable training and validation |
| 13788c3 | Academy v2 and frozen partitions |
| 78638c8 | Seven training conditions |
| 2164333 | Rotary decoder and presets |
| 63fe0bc | Twelve physical models, tests and fits |
| 57ab1e6 | Fifteen solver and regression comparisons |
| 99f130c | Domain-aware verification and numerical diagnostics |
| d5e18da | Constraint gradient and weighting experiments |
| 71bd559 | Expanded decoding budget, structured and auxiliary controls |
| 3c868f6 | CLI and NEXUS local API |
| c6390a6 | Version, configuration and validation |
| 3796edb | CPU workflow |

New checkpoint formats are separate from v0.2. Use the original commands with
original weights. The scientific tokenizer is unchanged.
