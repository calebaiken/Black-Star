# Power-transfer grading audit

**The original component scores were invalid.** At [25c2b60](https://github.com/calebaiken/Black-Star/blob/25c2b600634836a4c07dc1dcc668ffb68204705d/scripts/math_coverage.py#L35-L62), the script compared each prediction with itself. It credited `1` as the derivative of x² and could crash on zero. The [superseded JSON](math_coverage_25c2b60_invalid.json) and [prior report](https://github.com/calebaiken/Black-Star/blob/25c2b600634836a4c07dc1dcc668ffb68204705d/results/v05/BENCHMARK_PROGRESS.md) are retained solely for provenance. The historical [H summary](h_exact_scores.json) omitted missing answers from some denominators and does not establish H_terms performance.

## Independent regrade

[Grader revision](https://github.com/calebaiken/Black-Star/commit/40e90b9d0f8b1a6aaa6d1af6ac65bb57e8e9dc06) · [Released test results](math_coverage_released.json) · [Five diagnostic results](math_coverage.json)

Each panel has 504 monomial and 180 structural queries. The latter comprise 36 each of polynomial, product, composition, nested and tree. Counts below held separately on each panel. They must not be added to the original study's sample size.

| Control | Prior reported exact | Regraded exact | Missing | Leading coefficient | Leading exponent |
|---|---:|---:|---:|---:|---:|
| H_product | 504 | 504/684 | 180 | 504/684 | 504/684 |
| exact_fields_arithmetic | 504 under the E label | 504/684 | 180 | 504/684 | 504/684 |
| I_symbolic | 684 | 684/684 | 0 | 684/684 | 684/684 |
| H_exact | 684 in separate summary | 684/684 | 0 | 684/684 | 684/684 |
| H_terms | 684 in prior prose | 684/684 | 0 | 684/684 | 684/684 |

The totals survived independent grading because all produced answers in these runs were correct. Both partial controls abstained on all structural queries. There were zero malformed and zero wrong gradeable predictions. A wrong signed coefficient, an incorrect exponent or an extra lower-order term fails whole-answer equivalence. Regression tests cover all three.

* The [dataset oracle](../../blackstar/generalization/dataset.py) constructs exact rational series from generator parameters. Solvers receive only the prompt and domain. Each solver output and `row.answer` are independently parsed with the [bounded grader](../../blackstar/generalization/grading.py). `exact` denotes full coefficient equivalence in this script. `literal_exact` checks the exact string and agrees here.
* `missing`, `ungradeable`, `wrong` and `exact` partition all queries. `parse` counts gradeable predictions. The leading metrics `product` and `decrement` compare signed coefficient and exponent separately. A zero reference can earn exact credit but has no leading term. It is omitted from `leading_n`. Zero or absent predictions on nonzero references earn neither component. All references here are nonzero.
* The original experiment used training seeds 17–21 against **one** released split, verified by [partition freeze](partition_freeze.json). The historical component script instead called `held_out(seed)` five times. All six ordered dataset hashes are recorded separately. These are public regression cases.
* H_exact expands then calls SymPy differentiation. I_symbolic also uses SymPy. H_terms uses symbolic expansion and exact per-term power arithmetic. H_product fits a regression with supplied features. The exact-field control bypasses learned extraction. In [archived scores](scores.json) the actual E_exact_arithmetic used learned fields and scored 216, 203, 201, 214 and 205 of 684 in training-seed order. Those models were not retrained in this audit.
* The standalone neural experiment in `multiterm.py` is separate. With seed 7 and sizes 288/72/144, ten test prompts occurred in training. The corrected path preserves test rows, removes overlapping prompts from training and validation and reports context exclusions. One generated test reference at sizes 500/100/200 exceeded the frozen grader's AST cap. Only this exploratory study also grades bounded flat integer sums term by term. Its tiny training and reload tests establish execution, not generalization. Prior architectural ceilings and neural learning curves remain unverified.

## Reproduce from the repository root

Use fresh output filenames. Both commands validate partition disjointness. The released command also verifies the committed split hashes.

```sh
python -m scripts.math_coverage --output runs/coverage-five.json
python -m scripts.math_coverage --released --output runs/coverage-released.json
python -m pytest -q tests/test_math_coverage.py tests/test_multiterm_audit.py
```

See the [PR audit](../../opencode-research/PR11_AUDIT.md) for the separate OpenCode experiments and resource measurements.
