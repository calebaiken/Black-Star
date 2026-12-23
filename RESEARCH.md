# Black Star 0.5.0 · Mathematical Transfer

## What did the learned decisions contribute?

[New prospective tests](AUTONOMOUS_INTELLIGENCE_REPORT.md) separate
choosing operator sites from supplying calculus, and predicting forces
from identifying equations. The upward reader transferred a dependency
decision beyond training depth. An answer check still missed noncanonical
steps. A [local error analysis](AUTONOMOUS_OCCURRENCE_REPORT.md)
shows how the pointer differentiated an entire constant branch and
still got the right answer at each node.

A clean force history can distinguish observational twins within
a fixed library. Noise and overlapping families limit identification.
With matched encoder gradients the latent auxiliary traded phase accuracy
for a smaller state error. [Follow-up priorities](ROADMAP.md#research-priorities)
retain the negative results and test these mechanisms on fresh groups.

## Which supplied structures helped?

On [new expressions and physical systems](COMPOSITION_REPORT.md), a
parse tree supported perfect recognition on familiar operations in new
layouts. It did not resolve one unseen combination. Giving the network
the power's location helped on fresh examples. For dynamics, a supplied
polynomial basis outperformed a neural correction on the matching
Duffing law. On new long edges, enforcing attraction helped a central
force model while MessageGraph retained lower state error. The earlier
spring results below depend on that specific law and task. See the
[registered comparisons](COMPOSITION_PROTOCOL.md) and the
[remaining questions](ROADMAP.md).

## Which symmetries helped extrapolation?

In the [geometric dynamics study](GEOMETRIC_DYNAMICS_REPORT.md) both
geometric graphs reduced larger-separation errors across all five
confirmation pairs versus MessageGraph. Enforcing the potential gradient
also removed the directed model's spurious net impulse. The phase loss
increased circular error for both harmonic comparisons. In the Duffing
study, a continuous escape certificate explains selected large excursions
despite symplectic integration. These tests share the training laws with
the evaluation groups. Transfer to new laws remains untested.

## Do the order and arithmetic effects survive tighter controls?

The [Academy II follow-up](ACADEMY_FOLLOWUP_REPORT.md) used five
paired seeds, two fresh external samples and the same 480 training
examples. At 0.0005515 the strict Small decoder lost all correct
validation answers on addition and equations by step 300. Replay
retained more of these skills. Strict and reverse used the same middle
block of 100 equation batches. At both constant rates, all 60 blocked
fits had some correct validation equations at the end of that block
and none 50 updates later. The [timing audit](results/academy_ii_followup/order_audit.json)
is exploratory. A matched final practice block could test the role of
recency more directly.

An exploratory [answer reassignment](results/academy_ii_followup/answer_audit.csv)
kept each fit's output frequencies and broke the association between
answers and prompts within each task family. Shuffled Small scored
6.02% and 7.60% on the two parameter samples at the matched constant
rate. The expected scores after reassignment were 5.32% and 5.18%.
Strict Small rarely produced an answer belonging to the right family.
An advantage on these familiar targets is weak evidence of transfer.

The varied reader assigned every central exponent digit to the coefficient.
Digit masking repaired this particular layout. On sequences absent from
the masked training support, all-field accuracy stayed below 1.4% in
each panel. New tests should exclude familiar patterns after masking.

With true operands, rounding recovered many biased decrements. Exact
evaluation of the learned coefficients gave the same integer decisions
as FP32. Counterbalancing an irrelevant input helped the largest offset
test, but one seed accounted for the entire improvement at offset 3.
The linear control solved all tested decrements after rounding. The
experiment supplied the derivative route and independent arithmetic
labels, leaving selection of the rule open.

## What changes when task exposure is held fixed?

[Academy II](ACADEMY_II_REPORT.md) compares four permutations of identical
batches across addition, linear equations and differentiation. The 63-fit
study uses a separate catalogue, independent numerical supervision and a
300-update budget. Its degree shift is 7–9. The earlier five-seed study
below uses degrees 12–15 and a different training distribution.

## Can the models carry a mathematical operation to unfamiliar inputs?

**Some supervised components can. Direct answer generation failed this
test.** On 36 problems at degrees 12–15, all fifteen direct
decoding conditions got zero correct over five training seeds each.
The modular pipeline combined a learned tagger and supervised arithmetic
with supplied copying and rendering. It solved 166/180 trials. The same
pipeline scored only 24.04% across all 684 problems averaged over seeds.
Only the external symbolic solver solved any of the five new expression
families. [Results and ablations](GENERALIZATION.md)

Three observations narrow down the failure.

* **Arithmetic.** All five learned multiplicative units recovered the
  product on the original domain. Four additive units exploited correlations
  with coefficient and offset instead of recovering a stable decrement.
  Least squares on the same operands recovered the linear decrement.
* **Parsing.** Training on equal-width numbers fixed a specific reordered
  template. After replacing digits by a common token, the reader got all
  familiar patterns right and averaged 10.67% on unfamiliar patterns. A
  correct derivative can conceal a wrong constant.
* **Supervision.** Replay reduced easy-example forgetting compared with a
  strict progression. Full derivation supervision raised test equivalence
  by 0.91 percentage points over random mixed training. Equalizing the
  total supervised tokens reduced the change to 0.09 ± 0.42 points.

[SENTINEL](VERIFICATION.md) checked candidates without test labels. The
hybrid covered 30.41% of the 3,420 test trials. The independent rational
answer grader agreed on all returned answers. Only one more answer passed
than with exact arithmetic on predicted fields alone. Five seeds measure
training variability on these fixed problems. They cannot establish broad
mathematical reasoning, general proof search or calibrated confidence.

## Does physical structure predict extrapolation?

[Six-system comparisons](DYNAMICS_GUIDANCE.md) show why energy accuracy
and trajectory accuracy can diverge. At harmonic amplitude 1.25, angular
error accounted for about 99.4% of data-only state MSE. The energy penalty
reduced the radial contribution and increased the angular contribution.
On larger Newtonian orbits the same penalty reduced mean RMSE by 0.03662
and helped all five seeds. Early gradient conflict was weaker than a
constant rule at predicting the direction of the change on held-out systems.

Restricted Lagrangian and symplectic models used additional structural
knowledge. They improved all six mean primary errors, but their advantage
reversed at harmonic amplitude 2. Known-equation RK4 was substantially
more accurate. [Operator comparisons](BENCHMARKS.md) also reveal a
distribution limit. A 90% simultaneous band on a Fourier ensemble covered
61/64 clean heat functions at one step and 0/64 on new modes. Coverage for
Burgers fell from 59/64 to 0/64. Accuracy and uncertainty require separate
stress tests.

These are controlled CPU studies. [Repetition](REPRODUCIBILITY.md) recovered
all measured model weights and prediction hashes on the same runtime.
The adaptive solvers, spectral refinements, analytic controls and integer
oracles provide separate checks of specific equations and test labels.
External replication of the learned effects remains open.
[Future investigations](ROADMAP.md) should use fresh problems and systems.

# Black Star 0.4.0 · Verification

The [Dynamics audit](AUDIT_V03.md) found agreement across all five historical
manifests on the recorded runtime. Only the mechanical reference check used an
independently implemented numerical path. The learning results remain small
controlled studies.

[SENTINEL v3](VERIFICATION.md) made decisions on 1,464 of 1,488 labeled
held-out claims without a wrong decision in that sample. It abstained on the
remaining 24 labeled cases and all 48 ungradable controls. Coverage is specific
to the public template families. Post-study regressions identified additional
issues in guards, substitution, root comparison and boundary handling. These
results support scoped verification of structured claims. They give no
evidence that a neural model learned the checked operations.

# Black Star 0.3.0 · Dynamics development report

**Finding.** On fresh monomial targets, the rotary Nano memorized the entire
training set in all three seeds. It solved zero of the 15 unseen-degree problems
per seed. The original decoder and a rotary model with auxiliary numeric
supervision also scored zero there. An explicit product feature enabled perfect
transfer within the monomial representation. Supplying that feature encodes
part of the desired rule. No result here establishes independent rule discovery.

## Audit and evidence

The working tree started clean at [284f508](https://github.com/calebaiken/Black-Star/commit/284f5089b67b3741f5b8eb344ac179598555c14d),
matching origin/main. Three commits, no existing CI or lockfile. Reviewed the
repository instructions, model implementations, exercises, generators, solver,
verifier, tests and five saved result files. The package used setuptools,
Python ≥3.10, PyTorch ≥2.2 and SymPy ≥1.12. Baseline ran on Linux x86-64,
Python 3.12.14 and torch 2.16.0+cpu. All 46 tests and both Ruff checks passed.
The PINN gave residual RMS .0003901 and max position error .00003531. The
five-step comparison produced two reloadable checkpoints with finite [1,64,2]
rollouts. Short runs have high error.

The v0.2 recorded counts agree with the documentation. A stronger caveat
emerged from the old generator. All **78 distinct answer strings** among its
225 familiar holdouts occur in training. Of the 117 distinct challenge answers,
25 occur in training. The 180 unseen-power examples have only 18 targets.
The earlier addition/multiplication challenge also contains commuted products.
The 0.2 tables are historical observations. This work preserves them and
retrains the old architecture on new data for a controlled comparison.

The new code paths are listed in [PROJECT_STATE.json](PROJECT_STATE.json).
[Architecture cards](ARCHITECTURE.md) give shapes, assumptions, counts and
training measurements. [Benchmark notes](BENCHMARKS.md) derive the references.
[Changes](CHANGELOG.md) identify the implementation commits. Only compact
measurements are tracked. No Polyloquy changes, remote training or GPU training.

## Data and protocol

[Academy v2](blackstar/academy_v2.py) streams 39 families per parameter group.
The default 8 groups produce 312 records spanning arithmetic, algebra, calculus,
linear algebra and introductory mechanics. Each carries an ID, difficulty, prompt,
symbolic representation, assumptions, domain, short check or derivation, exact
answer, laws, verification status, split, version, provenance and a negative
candidate. Rational arithmetic and trusted SymPy constructors compare proposed
answers to references. A negative perturbs the first answer coordinate by one.
Some checks are algebraic rearrangements of the construction. These are local
consistency checks, with no independent physical-law oracle. This catalog is a
training resource, contains repeated answers and has no holdout claim.

The [controlled study](blackstar/transfer.py) uses its own records, frozen before
training in [13788c3](https://github.com/calebaiken/Black-Star/commit/13788c3).
SHA-256 over ordered JSON records is in [the split manifest](results/partitions.json).
For each degree 2–6, shuffle integers 1–25 using a local RNG seeded 23017.
Allocate 16 coefficients to training and nine to validation and controlled
holdouts. No repeated prompt or polynomial target within or across any partition,
including expansion and variable normalization. This blocks constant-shift,
commutation and renaming duplicates. Interpolation intentionally shares the
power-law template. Syntax and rename probes change coefficients too, so they
cannot isolate a pure formatting effect. The deep and compound sets require
new operations or structures together. The study has no natural-language texts.

| Partition | Examples = distinct targets | Test |
| --- | ---: | --- |
| train | 80 | Memorization of axⁿ derivatives |
| validation | 10 | Best checkpoint and adaptive sampling |
| parameter | 10 | Held-out coefficient/degree pairs |
| syntax | 10 | Commuted product with parentheses |
| rename | 10 | y instead of x |
| distractor | 5 | Add 999 |
| magnitude | 10 | Coefficients 101 and 207 |
| degree | 15 | Powers 7, 8 and 9 |
| depth | 5 | Nested compositions |
| structure | 5 | Shifted squares |
| combination | 5 | Sum of two monomials |
| family | 5 | Integration with zero constant |

### Language experiment

Thirty independent fits from scratch, seeds 7, 8 and 9 paired by method.
Each uses 300 AdamW updates, batch 16, no accumulation, norm clip 1, cosine
decay to 10% of initial rate and float32. Single CPU thread. Small uses two
64-wide blocks, four heads, context 64, 122,240 parameters and lr .003.
The baseline uses v0.2 Nano (1,049,472, width 144, four heads and four blocks,
context 48). Rotary Nano has 1,038,674 parameters and context 128. Both use
lr .001. Their mixed runs use identical sampled rows per seed, 31,709–31,753
supervised tokens, and different initial weights because the architectures differ.
Matching seed within the small-model study gives identical initialization.

Use answer-only mean token cross entropy averaged per example. Every 50 updates
measure canonical answer losses in three difficulty bins (degrees 2–3, 4–5, 6).
The strict curriculum spends 100 updates in each bin. Replay draws 25% from
earlier levels when available. Adaptive probabilities follow latest validation
loss plus .01. Derivation training appends verified multiplication and decrement
steps after an answer delimiter. The filtered condition rejects corrupted
answers and samples canonical or commuted products. Combined uses replay,
filtering and derivations. Derivation conditions see about 97k supervised tokens
versus about 32k and end answers at the delimiter. Only answers are scored.
The auxiliary Nano adds coefficient and degree MSE to mixed supervision. No
gradient passes through greedy tokens or discrete verification.

All comparisons use **last** weights at equal update budget. Best checkpoints
are available separately. Scores count verified polynomial identities under
declared x,y, including algebraic rewrites. Invalid and unterminated outputs
count as failures. All checkpoints were rescored with a uniform 25-token limit
after discovering that an initial cap of 20 excluded a 22-token target.
No fit was changed for that correction. Auxiliary and feature controls are
exploratory follow-ups after viewing the initial outcomes. No tuning on the
final scores. The sets are now public to development.

| Condition | Train /80 | Parameter /10 | Early-bin loss increase |
| --- | ---: | ---: | ---: |
| Small mixed, answer only | 65.67 ± 7.77 | 1.00 ± 0 | 0 |
| Strict curriculum | 15.67 ± .58 | 0 | 3.290 ± .175 |
| Replay | 67.00 ± 12.29 | .33 ± .58 | .032 ± .033 |
| Adaptive | 70.33 ± 5.86 | 1.67 ± 1.15 | 0 |
| Derivation | 74.33 ± 3.51 | .67 ± .58 | .027 ± .033 |
| Filtered | 34.00 ± 9.54 | 0 | .024 ± .021 |
| Combined | 33.33 ± 8.74 | .33 ± .58 | .321 ± .024 |
| Baseline Nano | 79.33 ± 1.15 | 1.67 ± .58 | 0 |
| Rotary Nano | 80 ± 0 | 1.00 ± 1.00 | 0 |
| Rotary + auxiliary | 80 ± 0 | 1.33 ± .58 | 0 |

Numbers are seed means ± sample SD, with exact zeros shown as 0. Forgetting
is the final minus minimum recorded early-bin training loss in nats/token.
Strict staging loses early skills. Replay mitigates that proxy but did little
for unseen coefficients. Every neural condition scored zero verified answers
on each of the remaining nine evaluation partitions, totaling 70 prompts per
run. Seeds reuse prompts. Three seeds cannot establish statistical significance.

[Machine-readable results](results/transfer.json) store per-run split arrays in
**exact, verified, invalid** order, exposure per bin, best step, parameter count,
throughput, duration, checkpoint directory and SHA-256 of last.pt. Comparisons
are mean and SD of verified counts, plus forgetting. The 30 training loops
recorded 185.1 s summed wall time with validation, excluding final evaluation
and most setup. Output bytes and timings can differ on rerun. Only the checkpoint
for the original local run should match its file hash.

[Structured controls](blackstar/structure.py) parse a univariate polynomial
with a single nonconstant integer monomial. Fit least squares to coefficient
and exponent, round to integers, then insert the variable symbol. Features
[1,a,n] gave 16/80 train and 0/15 unseen degrees. Adding an produced 80/80
and 15/15 plus all magnitude, syntax, rename, parameter and distractor examples.
Both controls abstained on all 20 depth, structure, combination and integration
prompts. Parsing, rounding and the output schema give strong prior knowledge.

## Physical predictions

The fifteen [system runs](results/physics.json) measure solution maps. The
following table reports state or field RMSE, including initial samples for
mechanics. The last three columns all use extrapolation data. Classical solver
means RK4 for mechanics or finite differences with RK4 for fields. On linear
amplitude families, an affine map recovers the solution to rounding precision.

| System | Neural in | Neural out | Cubic out | Solver out |
| --- | ---: | ---: | ---: | ---: |
| Harmonic | .00452 | .0669 | <1e−14 | 1.32e−6 |
| Damped | .00404 | .0579 | <1e−14 | 1.06e−6 |
| Driven | .00473 | .0666 | <1e−14 | 1.40e−6 |
| Duffing | .0314 | .4303 | .1305 | 3.23e−5 |
| Pendulum | .00567 | .0803 | .00452 | 7.17e−7 |
| Double pendulum | .00524 | .0708 | .0154 | 1.25e−5 |
| Relative gravity | .0222 | .1396 | .0897 | 5.35e−9 |
| Heat | .00289 | .0414 | <1e−14 | .000183 |
| Wave | .00432 | .0617 | <1e−14 | .0000532 |
| Burgers | .00176 | .0193 | .00173 | .0000145 |
| Heat 2D | .00111 | .0126 | <1e−14 | .000174 |
| Stationary | .00286 | .0127 | .0000762 | <1e−14 |
| Box | .00710 | .0427 | .0163 | .000165 |
| Quantum oscillator | .00445 | .0232 | .00650 | .00193 |
| Free packet | .00432 | .0371 | .00417 | .00491 |

Cubic regression had lower extrapolation RMSE than the small neural fit in
all fifteen cases. Solver access to the governing laws differs from regression.
For the stationary eigenmode, phase alignment removes the uniform phase error.
See the residual diagnostic before interpreting its near-zero RMSE.

### Do continuous constraints help?

[Paired ablation](results/constraints.json) uses a two-hidden-layer width-24
tanh network to predict z′=z+.1f(z). Seeds 7–9, 300 Adam updates at .005, 32
fresh exact harmonic transitions per update, amplitudes [.5,1), step .1.
Evaluate on 32 evenly spaced phases and 64 free steps as in v0.2. Each active
term adds .2 times mean squared implicit midpoint defect, energy change or odd
symmetry defect. Ramping multiplies by update fraction. Adaptive weighting
multiplies by the ratio of data to constraint gradient norms clipped to [.05,20].
The modular objective divides each residual by a supplied characteristic scale
(unit scale here). The log samples component errors, norms and gradient cosines
at updates 1, 151 and 300.

| Terms | RMSE at .75 | RMSE at 1.25 |
| --- | ---: | ---: |
| Data | .0254 ± .0036 | .3226 ± .0180 |
| Equation | .0251 ± .0036 | .3230 ± .0180 |
| Energy | .0248 ± .0032 | .3248 ± .0198 |
| Odd symmetry | .0238 ± .0015 | .3358 ± .0143 |
| All fixed | .0237 ± .0011 | .3343 ± .0148 |
| All ramped | .0239 ± .0053 | .3242 ± .0107 |
| All adaptive | .0229 ± .0019 | .3350 ± .0197 |

For fixed combined penalties, 3 of 27 sampled constraint gradients opposed
the data gradient. Every constraint variant had a higher mean out-of-range
error than data alone. Sparse samples do not show causation. The older transformer
experiment used a different architecture and budget.

## Verification and limits

SENTINEL keeps seven integer SI dimensions and rational conversions. Natural
units use ℏ=c=1 only for mechanical mass dimensions. Polynomial checks accept
explicitly declared variables. A single outer variable divisor retains a nonzero
condition. An antiderivative check allows arbitrary constants. Fix the initial
value separately when the constant matters. The grammar retains character,
node, degree and expansion limits. Calls, unrestricted rational expressions
and general transcendental identities remain unsupported. No evaluation of
generated Python. Numerical reports concern supplied residual samples only.
Domain restrictions, unit consistency, finite precision and unsupported
operations are distinct from proof of a law.

Validation includes malformed syntax, missing factors, bad signs and powers,
wrong variables, unlicensed division, calculus mistakes, violated balances,
nonfinite or underresolved residuals, causality and checkpoint restoration.
See [contributing](CONTRIBUTING.md) for exact checks. The implementation was
tested locally on CPU. CUDA, MPS, Windows, hosted CI, external replication,
clinical or operational use, and real Polyloquy integration remain unvalidated.

## Reproduction and checkpoint manifest

After installing as in the README, run from the repository root with fresh
output directories. Use `--resume` for an existing compatible run. Avoid
changing thread count, dataset generator, framework version or training budget
between checkpoints. The comparison uses one thread.

```powershell
python -m blackstar train configs/transfer.json runs/transfer
python -m blackstar train configs/nano.json runs/nano-paired
python -m blackstar train configs/auxiliary.json runs/auxiliary
python -m examples.summarize
python -m blackstar evaluate runs/nano-paired/nano-mixed-7/last.pt
python -m blackstar predict runs/nano-paired/nano-mixed-7/last.pt "diff 3*x**4"
python -m blackstar inspect runs/nano-paired/nano-mixed-7/best.pt
python -m blackstar dataset --size 8
python -m examples.models
python -m examples.constraints
python -m blackstar benchmark all --output runs/physics-replica.json
```

Each model-method-seed directory contains last.pt (resume), best.pt (inference),
history.json and scores.json. The 30 runs occupy about 187 MiB together in the
development workspace. Git excludes these files. Other experiments save compact
scores and discard transient weights. CPU model-state estimates for FP32 AdamW
are 16 bytes per parameter before activations, attention and allocator overhead.
The two larger presets passed full-context finite CPU forwards. Genesis has
14,274,434 parameters and Proto has 71,019,266. Neither was trained.

For a future CUDA machine only, `python -m blackstar train configs/gpu.json runs/genesis`
selects Genesis at 1,200 updates per seed, microbatch 32 with accumulation 4,
320 training examples, three seeds. Budget at least 218 MiB for parameters,
gradients and optimizer moments alone, plus activations and runtime. Allow
about 660 MiB for three pairs of uncompressed last/best checkpoints. Hardware
performance is unmeasured. No paid infrastructure is required for the CPU study.

## Open work at the end of 0.3

The command-line training study focuses on derivatives. The full 39-family
catalog has no joint transfer result. No preference optimization, reinforcement
learning, learned expert coordination, proof search, adaptive ODE solver,
spectral baseline sweep or sample-efficiency curve is claimed. The strongest
next test is a blinded partition comparing learned parsing plus multiplication
against the supplied product feature. Then match supervised tokens across
derivation and answer-only conditions, and test multi-seed operator fits on
unseen initial functions. See [roadmap](ROADMAP.md).
