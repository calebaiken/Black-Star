# SENTINEL v3 · scoped scientific verification

**On 1,536 frozen challenges, v3 accepted 744 of 744 correct claims, rejected
720 of 744 corrupted claims and abstained on the remaining 72 requests.**
Those include 24 unconditional cancellations that need a domain restriction and
48 controls with no truth label. No incorrect decisions were observed on these
templates. A few new regression tests outside that suite exposed real gaps,
described below. Neither the verdicts nor the measured rates are calibrated
probabilities.

## Reproduce the study

From a checkout with the package installed, use new output filenames.

```powershell
python -m examples.adversaries results/v04/blind.seed
python -m examples.verify_study --output runs/dev-v3.json
python -m examples.verify_study --split blind --seed-file results/v04/blind.seed --output runs/held-v3.json
python -m blackstar request configs/verify_v3.json
python -m blackstar schema response
```

[Protocol](VERIFICATION_PROTOCOL.md) and [hashes](results/v04/verification_freeze.json)
were committed at `cceb668`, before implementation. [Generation](examples/adversaries.py)
uses exact identities and specified physical balances without importing the
verifier or SymPy. Each group has 31 correct/corrupted pairs and two unknowns.
The development set contains six groups, the held-out set 24. Coefficients,
variable names and complete requests differ. The seed stayed local through
the [scorer](examples/verify_study.py) lock at `5569028` and was published with
the first scores at `dbc5fd0`. The template set was known. Blinding here
protects individual instances only. Label construction and verification
are separate code, with no external adjudication.

| Held-out measure | Legacy v2 adapter | v3 |
| --- | ---: | ---: |
| Correct acceptance / 744 | 168 | 744 |
| False acceptance / 744 | 0 | 0 |
| Correct rejection / 744 | 168 | 720 |
| False rejection / 744 | 0 | 0 |
| Coverage of 1,488 labeled claims | 22.58% | 98.39% |
| Correct among decisions | 336/336 | 1,464/1,464 |
| Abstention on all 1,536 | 78.13% | 4.69% |
| Abstention on unknowns | 48/48 | 48/48 |
| Elapsed seconds | 0.851 | 3.976 |
| CPU seconds | 0.849 | 3.972 |
| Peak traced Python bytes | 3,057,929 | 3,342,041 |

[Development](results/v04/verification_development.json) and
[held-out](results/v04/verification_blind.json) records break down the counts
and rates by operation, difficulty and corruption. On development v3 accepted
186 valid claims and rejected 180 invalid claims, abstaining 18 times. The
v2 adapter only attempts eligible identities, derivatives and primitives.
The increase in coverage reflects the broader grammar. In-process timings
include Python allocation tracing, exclude imports and do not measure process
startup or all native allocations. All timings depend on the machine.

**Exploratory checks after unblinding.** The first suite missed cases where
division by `x` in `x=x` vanished in the simplified result, a newly substituted
symbol lacked a nonzero guarantee, a pole coincided with a boundary condition,
or a root had two algebraically equivalent forms. Commit `a4d6566` adds
regressions, checks requested equation forms and excludes trivial differential
operators. Rechecking all 1,536 requests produced the same ordered v2 and v3
verdict hashes as the first run. Keep the first run for comparison. Future
evaluation needs new expression structures and independently authored claims.

## Ask a precise question

```python
from blackstar.sentinel_v3 import Context, Step, check, verify, verify_step

assert verify("sqrt(x**2)", "abs(x)").outcome == "VERIFIED"
assert verify("x/x", "1").obligations == ("x != 0",)
assert verify("x/x", "1", Context(nonzero=("x",))).outcome == "VERIFIED"
all_roots = check({"check": "solution_set", "reference": "x**2=9", "solutions": ["3", "-3"]})
step = Step("x=3", "x**2=9", "power", operand="2", claim="implies")
report = verify_step(step)
assert report.outcome == "VERIFIED" and report.extraneous == ("-3",)
```

The last step establishes a necessary condition. Recovering a full solution
requires checking the roots against the original equation. Use `equivalent` for
equality of solution sets, `implies` for old ⇒ new and `implied_by` for new ⇒
old. `solution_set` checks a complete finite list, including excluded points.
Lost roots imply a sufficient but incomplete condition when the surviving
roots are valid. Added roots imply a necessary condition when none were lost.
Both can happen. A derivation with remaining obligations is partial even if
every requested implication is true.

Use [the worked request](configs/verify_v3.json) for connected steps with
original question, expression, context, manipulation, operand, result and
justification. The report retains each step with its evidence and obligations.
Free text is a record of intent. Only the structured operations are checked.
A checked chain alone cannot establish that the author's original prose was
modeled correctly or that the requested final form is unique.

| Outcome | Interpretation for an unconditional claim |
| --- | --- |
| VERIFIED | The requested relation or sampled tolerance holds within stated scope |
| CONTRADICTED | A difference, counterexample or incompatible physical premise was found |
| INCOMPLETE_SOLUTION | Valid subset, missing branches or a missing arbitrary constant |
| EXTRANEOUS_SOLUTION | Additional invalid choices in the submitted relation |
| DOMAIN_VIOLATION | An operation violates the stated domain |
| DIMENSIONALLY_INCONSISTENT | Incompatible SI powers or conventions |
| PARTIALLY_VERIFIED | Some checks passed, further work remains |
| ASSUMPTION_DEPENDENT | Additional restrictions or physical premises required |
| NUMERICALLY_UNRESOLVED | Nonfinite or too close to numerical resolution |
| UNSUPPORTED | Outside the available syntax or proof rules |
| INCONCLUSIVE | No reliable decision within the proof or resource limits |

## Scope and safety

* Use real variables by default. Declare all symbols and their SI dimensions
  explicitly when using more than `x`. `complex` permits `I`. `integer` and
  individual sign, integer and nonzero constraints restrict the domain.
  Dependencies block derivatives that require an unspecified chain rule.
  Principal roots and logs apply. Real fractional powers require the
  nonnegative branch, with strict positivity for negative powers. Specify a
  positive base for smooth fractional-power calculus. General complex branch
  analysis, inequalities, arbitrary piecewise differentiation and arbitrary
  integration are outside scope.
* The AST allowlist accepts bounded integers, `pi`, declared names, `+ - * / **`,
  parentheses, `abs sqrt sin cos log exp` and an outer conditional such as
  `x if x>=0 else -x`. Thresholds are rational. Boundaries get separate checks.
  Negative exponents use `x**(-2)` and fractions use `x**(3/2)`. Denominators
  contribute guards before cancellation. Exact comparison uses bounded symbolic
  numerator expansion and selected identities. Point probes can refute a claim.
  Passing those probes never proves identity.
* Equation solving covers univariate linear and quadratic rational polynomials,
  higher degrees through eight when fully split over the rationals, rational
  exclusions and selected principal roots. Roots are checked on the original
  expression. Linear parameterized rearrangements track nonzero factors.
  `add`, `subtract`, `multiply`, `divide`, `power` and `root` need an operand.
  On an expression they check the operation's result. On an equation they
  check both sides and the change in solutions. `factor` and `expand` check
  identity and a syntactic shape, without promising irreducibility. Other
  steps include `rearrange`, `simplify`, `piecewise`, `substitute`,
  `differentiate`, `integrate` and `general_integral`.
* `derivative` differentiates the reference. `primitive` differentiates the
  candidate. `general_integral` also checks for a free additive constant
  on a connected interval. Declare `C` in the context. `definite_integral`
  uses exact polynomial integration between rational endpoints. `limit`
  covers finite limits of rational functions at interior rational points.
* No model text is run as code. The parser constructs symbolic objects from
  vetted nodes, with 256 ASCII characters, 96 AST nodes, depth 14,
  at most 12 symbols, bounded rational powers and explicit expansion budgets.
  A proof can contain at most 32 steps. For untrusted input use NEXUS v2,
  which runs verification in a fresh interpreter with JSON pipes, a 64 KiB
  input cap, a default 15-second timeout and, on Linux, a 512 MiB ceiling on
  additional virtual allocations after imports. A stopped worker abstains.
  The in-process Python API is for bounded local studies. OS isolation and
  resource ceilings vary by platform. This is a local tool, with no public
  request server or remote file loading.

## Physical evidence

Dimensions follow kg, m, s, A, K, mol, cd order. Symbol declarations refer to
coherent SI variables. Convert magnitudes separately with `convert` using
integer, decimal or fraction strings. Exact scale factors include eV and kWh.
Use absolute temperatures for K, degC and degF. Compound units allow multiplication,
division and signed powers such as `kg*m^2/s^2`. `natural` computes only the
energy exponent M−L−T when `hbar=c=1` is explicitly specified. Matching powers
alone cannot validate a physical assumption or a numerical factor.

`ode` coefficients run from derivative order zero upward. `pde` terms specify
a coefficient and a sequence of derivative axes. Sum equals forcing. Check up
to fourth derivatives on smooth real fields, with up to twelve optional initial
or boundary conditions. A zero residual establishes no uniqueness. `symmetry`
tests even or odd parity under reflection on an applicable domain.

`balance` takes [time] energy or [time, component] momentum or angular momentum.
State the system, frame and origin when preparing data. The optional
`physical.particle_invariants` helper uses inertial Cartesian [time, particle, 3]
positions and velocities, positive masses and total potential energy.
Conservation requires isolation, conservative dynamics, central forces or
vanishing external force/torque as appropriate. In damped, driven or externally
forced cases supply signed work, impulse or angular impulse per interval.
The checker compares increments and cumulative drift. Inputs must use consistent
units. The tool cannot infer unobserved fluxes.

`probability` checks nonnegative uniform-grid densities by rectangular
quadrature. `convergence` uses successive differences on aligned samples at a
fixed refinement ratio. `residual` compares the normalized maximum error with
the supplied tolerance, screening against a machine-epsilon margin. This is a
resolution heuristic. Grid error, model bias, poor conditioning or an incorrect
but converging method can still invalidate a scientific conclusion.

## NEXUS v2

Use `python -m blackstar schema` for the 2020-12 request schema, or name any
definition in [schemas.py](blackstar/schemas.py). Responses bind each operation
to a typed payload and provenance. The schema identifies mathematical questions,
derivations, differential equations, simulation requests, physical quantities,
measurements, uncertainty, evidence, predictions, capabilities, checkpoint
metadata and reports. Protocol errors include unknown fields, incompatible
versions, nonfinite values and unavailable operations. Unsupported mathematics
inside a valid request returns a verification report.

```python
from blackstar.provider import LocalProvider

api = LocalProvider()
caps = api.request({"version": "nexus-2", "operation": "capabilities", "inputs": {}})
assert not caps["payload"]["predict"]["available"]
```

Only a trusted local caller can attach a compatible Dynamics language checkpoint
through the constructor or CLI `--checkpoint`. Its hash, model, tokenizer, seed,
step and dataset identify the prediction. A null uncertainty means unestimated.
Capabilities distinguish mechanism, availability and research status.
`nexus-1` and `sentinel-2` are retained for historical studies. No Polyloquy
code, deployment, external measurements or remote research repositories are
required.

## Follow-up beyond the original templates

A separate review after the first release of labels exposed errors the
original challenge could not measure. For example, the verifier called y
an even function of x despite an explicit dependency y(x). It rejected a
valid simultaneous swap under x ≠ y. On x > 0 it called −1 a sufficient
solution of the identity x=x. It also evaluated only one side of a boundary
condition at the boundary, and a fixed additive tolerance allowed constant
refinement differences to pass a tiny positive order threshold.

[New scope regressions](tests/test_scope_regressions.py) and
[precision tests](tests/test_physical_verification.py) cover these failures.
Changes `bcc4d1a` and `8ec333d` track dependencies, evaluate exclusions
and boundary values simultaneously, and screen precision before accepting
evidence. Both the development and blind outcome hashes, subgroup scores and
error lists stayed identical on the original challenge.

We then locked a [supplemental challenge](VERIFICATION_PROTOCOL.md) with
the revised verifier at `cc099c8` and kept its [first results](results/v04/structural_first.json)
at `5c83f25`. It uses independent forward differences to recover factored
polynomials, integer enumeration, complex shifts, multi-step operations and
physical controls. No full request matches either old split. These groups
were written with knowledge of earlier failures. Only the random instances
were hidden. This is an internal stress test.

| First supplemental run | Result |
| --- | ---: |
| Accepted valid / rejected invalid | 445/512 and 445/512 |
| False acceptance / false rejection | 0/512 and 0/512 |
| Labeled coverage | 890/1,024 (86.91%) |
| Correct among decisions | 890/890 |
| All abstentions | 198/1,088 (18.20%) |
| Abstentions on ungraded claims | 64/64 |
| Wall / CPU seconds | 9.676 / 9.675 |
| Peak traced Python bytes | 8,516,807 |

Of the 134 abstentions on labeled items, 64 involved nonlinear
reparameterizations of an integration constant, 32 involved a sign error
in parameterized motion equations and 32 required proving that a squared
exclusion removed a simple pole. Six interval integrals had answer literals
above the configured bound. Unsupported reasoning remains an abstention.
The expression budgets are unchanged.

**Further checks after both evaluations.** In `aaada2d` we corrected
a failure of generality. For example, x²/2+C+y differentiates to x for
fixed C and y, but y(C)=−C would collapse the family to just one
primitive. With an undeclared functional form for y(C), SENTINEL now
requests evidence that C can vary independently. It still recognizes
the particular primitive.

In `1c34d4f` we corrected a resolution failure. At declared float32
precision, [8e−45, 2e−45, 1e−45] has two equal rounded samples. A
computation on the incoming doubles alone previously reported convergence.
The checker now abstains on subnormal samples, unresolved scales and
decisions reversed by float32 rounding. Exact power-of-two rescaling
protects vector norms from overflow and underflow. The estimate describes
a finite sample and remains a heuristic.

Two further off-suite failures affected physical evidence. At tolerance
99,999,998 a residual of 99,999,997 passed the former absolute margin,
even though it rounds to 100,000,000 in float32. At large magnitudes,
adding a fixed epsilon to a double can also leave the value unchanged.
The screen now compares the signed gap with twice epsilon times the
largest of one, the measured relative error and the conditioning estimate.
This is a local resolution check. It cannot bound measurement errors or the
accumulated numerical errors of an unknown upstream algorithm.

The differential checker also used to accept a derivative coefficient
such as (x+1)²−x²−2x−1 because its syntax differed from zero. It now
combines like derivatives and requires evidence that at least one
coefficient of a derivative is nonzero somewhere in the domain. A
vacuous or unresolved differential operator receives no certificate.

### Finite integer cross-check

We conducted an [exploratory enumeration](examples/audit_integer_sets.py)
after seeing both studies. The families are (x−a)(x−b)/(x−c)=d and
√(mx+k)=x−b for integer coefficients from −2 to 2, a≤b and m≠0.
We use seven integer domains including signs and exclusions. Cases
with no admissible radicand are omitted by construction. Multiplying by
x−c or squaring gives a monic quadratic with linear coefficient of magnitude
at most 6 and constant of magnitude at most 8. Cauchy's root bound places
all possible integer solutions in [−9,9]. The oracle checks each integer
with exact arithmetic, excluding poles and requiring x−b≥0 for roots.

[First run](results/v04/integer_sets_first.json) at `bcbed7f` compared
3,215 complete lists, 3,215 with an extra entry and 1,028 with one solution
removed. Of 7,458 trials, 7,317 matched and 141 were unsupported. No wrong
classification occurred. All abstentions involved radicals such as √(2x),
which the symbolic backend can rewrite as √2 times √x. Squaring the whole
product yields candidates. We then check every candidate in the original
unsquared relation with its domain restrictions intact.

[Same-grid replay](results/v04/integer_sets_recheck.json) matched all 7,458.
This post-repair score is regression evidence for these two families.
It cannot estimate performance on unseen structures. Run
`python -m examples.audit_integer_sets runs/integer-sets.json` for full
counts by family and domain.

### Replaying the original challenges

The complete replay after these changes preserved all ordered outcomes
and subgroup results on the three datasets. [CI](tests/test_challenge.py)
also checks all 3,008 decisions or abstentions without running the profiler.

`python -m examples.structural_claims results/v04/structural.seed`
recomputes the commitment. To replay the scored requests use
`python -m examples.score_structural results/v04/structural.seed runs/structural-check.json`.

## Verifying a trained transfer prediction

The [local example](configs/hybrid_v05.json) uses the paired `D_extract`
and `nmu` checkpoints from the [demo](REPRODUCIBILITY.md). Paths belong
to the trusted caller. The capability `verified_derivative` is available
only with both compatible files. Method, seed, tokenizer, development
fingerprint and training configuration must agree.

```powershell
python -m blackstar request configs/hybrid_v05.json --checkpoint runs/demo/D_extract-17/last.pt --arithmetic-checkpoint runs/demo/nmu-17/last.pt
```

For `diff 54*x**13+3` the original direct answer `326*x**2` failed the
derivative check. The learned readout plus arithmetic gave `702*x**12`
and passed. If both fail, the provider tries exact arithmetic on the
predicted fields. It returns null if no candidate passes. The response
retains each attempted candidate, the independent source check, both
checkpoint fingerprints and the accepted route. A missing prediction
has no report. No reference answer is requested or used.

The [experiment](GENERALIZATION.md) uses the same decision order on
generated data, with in-process checks. The local interface isolates
verification by default. Direct `predict` still returns unchecked text.
Transfer `evaluate` scores the decoder only on the public training and
validation sets. The separate locked [study](TRANSFER_PROTOCOL.md) scores
the hybrid, including its abstentions, on the held-out inputs.
