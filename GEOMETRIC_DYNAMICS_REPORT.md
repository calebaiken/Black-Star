# Which geometric constraints helped prediction?

[Preregistration](GEOMETRIC_REASONING_PROTOCOL.md) · [Models and guarantees](GEOMETRY_ARCHITECTURE.md) ·
[Tables and per-path evidence](results/geometry/README.md) · [Reproduction](GEOMETRY_REPRODUCIBILITY.md)

**Both geometric graphs transferred better than MessageGraph to larger
spring configurations.** With 300 updates, mean normalized rollout error
fell from 0.6240 to 0.0518 for the directed graph and to 0.0412 for
the potential gradient. The directed model still generated spurious
impulse. Both models knew to use distances and relative vectors.

**Adding the tested phase loss made the harmonic phase error worse.** The
effect had the same sign in every confirmation seed for both the residual
and the separable map. Even a model constrained to stay on the correct
energy circle accumulated a mean lag of 3.98 radians in 19.2 time units.

These results concern transfer to new initial conditions under six fixed
dimensionless laws. They give no evidence of general reasoning, autonomous
discovery of physical laws or transfer to an unseen physical law.

## What was fixed, and when

The new research branch starts at `50891cd6e19b987e50920cf1b3456f8da75c6381`,
the tip of `research/academy-ii-followup` at the audit. It includes the
SENTINEL v3, mathematical transfer, Academy II and follow-up reviews in
that order. The [baseline record](results/geometry/baseline.json) lists
every branch SHA, the four open reviews and 453 passing tests on a clean
tree before implementation.

| Revision | Commitment |
| --- | --- |
| `8e81dba` | Fresh integer group descriptors, split exclusions and paired minibatch schedules |
| `07262cc` | Six hypotheses, signs, metrics, controls, timing rule and analysis |
| `ca921ec`, `dcf4f4f` | Training, scoring and analysis implementations before the pilot |
| `8127fb9` | 105 pilot fits, checkpoint hashes and confirmation prefixes calculated from CPU time |
| `9083362` | 175 confirmation fits and checkpoint hashes before either stage's test scores |
| `7d8fa87`, `21fab46` | First pilot and confirmation results, respectively |
| `f7be6d7` | Exploratory check of angular speed, devised **after** pilot scoring and before confirmation scoring |

All learned comparisons use PyTorch on one CPU thread in FP64, batch
16, AdamW at a constant 0.004 and 300 updates. For each system and seed,
all methods see the same 4,800 initial-state presentations in the same
order, ten passes over 480 inputs. Augmentation transforms a batch in
place of its original view. The matched architectures also share starting
parameters. Graphs learn initial forces. Oscillators learn four successive
states by rolling out a map. Validation every 30 steps never selected the
reported weights. The primary endpoint always uses step 300.

### What counts as a new case?

| Independent grouping unit within a stage | Train | Validation | Test in range | Test at larger scale | New size | Symmetry only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Planar configuration | 480 | 30 | 40 | 40 | 40 | 42 |
| Oscillator amplitude | 120 | 12 | 24 | 24 | — | — |

Pilot and confirmation have separate catalogues. Including smoke data, the
[design](results/geometry/design/index.json) has 1,448 unique spring keys
and 386 distinct amplitudes. An exact multiset of integer squared distances
excludes translated, rotated, reflected and relabeled copies even if
masses or momenta differ. The test can exclude unrelated shapes with the
same multiset. It makes no claim about intersections of entire trajectories.
One amplitude groups four initial phases and is reused across oscillator
laws. The deterministic descriptors are public. Future experiments must
reserve fresh groups for new transfer claims.

## Primary results

Entries are **first method minus second**. A negative mean meets the
registered direction on this sample. The pilot uses seeds 101–103. The
confirmation uses 201–205. The 95% percentile intervals use 4,000 paired
draws of seeds and physical groups, stratifying springs by particle count.
All methods share a draw. The four phase views stay together. Only the
confirmation determines the decision.

| ID | Comparison and endpoint at larger scale | Pilot mean | Confirmation mean | Seed SD | 95% interval | Direction supported |
| --- | --- | ---: | ---: | ---: | --- | --- |
| G1 | Potential − MessageGraph, state NRMSE | −0.52224 | −0.58283 | 0.03859 | [−0.62717, −0.54102] | Yes |
| G2 | Directed − MessageGraph, state NRMSE | −0.51382 | −0.57222 | 0.03838 | [−0.61579, −0.53007] | Yes |
| G3 | Potential − directed, momentum drift | −0.01445 | −0.01657 | 0.00817 | [−0.02374, −0.00988] | Yes, structural |
| P1 | Residual with phase − data, circular MSE | +0.05982 | +0.04727 | 0.02568 | [+0.02586, +0.06620] | No |
| P2 | Separable with phase − separable, circular MSE | +0.01877 | +0.04648 | 0.01554 | [+0.03067, +0.06189] | No |
| P3 | Action with phase − residual with phase, true energy drift | −0.17914 | −0.13911 | 0.05518 | [−0.18036, −0.08978] | Yes, structural |

| Difference | Seed 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | −0.61516 | −0.54275 | −0.63034 | −0.55161 | −0.57430 |
| G2 | −0.59536 | −0.52847 | −0.61996 | −0.53871 | −0.57858 |
| G3 | −0.02643 | −0.01291 | −0.00693 | −0.01293 | −0.02366 |
| P1 | +0.03850 | +0.05694 | +0.00725 | +0.05977 | +0.07389 |
| P2 | +0.04497 | +0.06047 | +0.06391 | +0.03449 | +0.02857 |
| P3 | −0.17492 | −0.17640 | −0.12291 | −0.04892 | −0.17242 |

Every primary comparison resolved. The [pilot](results/geometry/pilot/evaluation/analysis.json)
and [confirmation](results/geometry/confirm/evaluation/analysis.json)
contain all unrounded seed values and decisions. The intervals are
conditional on these training sets and laws. Five seeds give limited
information about variation in training. There is no adjustment for
multiple comparisons. Secondary results below are descriptive.

## Free planar springs

The particles have unequal masses and interact via a quadratic plus
quartic pair potential. All methods receive the same measured masses in
the kick–drift–kick integrator. The new models are supplied the Euclidean
representation and graph structure. They learn the scalar functions.
The classical control gets the true force.

Train and test in range use 2–6 particles with RMS pair separation
0.55–1.0. The larger-scale test uses 1.35–1.85. The size test holds out
7 and 8 particles at the original scale. One-step and rollout RMSE below
refer to larger separations. For state NRMSE, divide each trajectory's
RMSE in positions and momenta by its reference RMS, then average. The
free rollout includes 80 steps of length 0.04.

| Force predictor | Parameters | One-step RMSE | Rollout RMSE | In-range NRMSE | Larger NRMSE | New size NRMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Packed MLP | 3,296 | 0.03511 | 0.49449 | 0.41914 | 0.64687 | 0.87907 |
| Augmented MLP | 3,296 | 0.03752 | 0.54098 | 0.60277 | 0.70848 | 1.01574 |
| MessageGraph | 1,862 | 0.03713 | 0.47968 | 0.32502 | 0.62405 | 0.42960 |
| PairwiseForce | 1,761 | 0.01342 | 0.13658 | 0.03007 | 0.16657 | 0.04074 |
| Directed equivariant graph | 1,759 | 0.00450 | 0.04233 | 0.03262 | 0.05183 | 0.04417 |
| Potential gradient | 1,759 | 0.00372 | 0.03385 | 0.01968 | 0.04121 | 0.02719 |

The potential's paired difference from the directed graph was −0.01062
[−0.01663, −0.00249]. It was better in four of five seeds. PairwiseForce
beat the directed graph on in-range and size means. Augmentation increased
larger-scale NRMSE relative to the MLP by 0.06160 [0.02194, 0.10813] at
this budget. The packed MLPs had two output slots without training cases.
Their size scores mix that limitation with transfer to more particles.

### Separate probes of symmetry and conservation

The first three columns give **maximum** defects under a composed
translation, rotation, reflection and permutation on 42 dedicated
configurations across all five seeds. The last three give **mean** drift
and Jacobian errors on the 40 larger-separation groups. The
[full action table](results/geometry/confirm/evaluation/symmetry.csv)
also reports each transformation separately, including absolute map errors.

| Model | Force absolute | Force relative | Step relative | Momentum drift | Angular momentum drift | Symplectic defect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 1.241 | 3.235 | 0.125 | 0.493 | 0.226 | 0.00665 |
| Augmented | 1.079 | 1.947 | 0.102 | 0.753 | 0.229 | 0.00711 |
| MessageGraph | 0.751 | 1.515 | 0.0677 | 0.454 | 0.178 | 0.00520 |
| PairwiseForce | 5.31e−16 | 6.43e−16 | 6.27e−16 | 1.09e−15 | 4.29e−16 | 1.07e−16 |
| Directed | 6.03e−16 | 5.75e−16 | 5.46e−16 | 0.01657 | 0.00319 | 8.15e−4 |
| Potential | 5.71e−16 | 6.59e−16 | 6.21e−16 | 1.04e−15 | 4.62e−16 | 9.57e−17 |

The directed graph uses ordered neighborhoods. Its messages transform
correctly but need not cancel in pairs. Differentiating the invariant
potential forces the net force and torque to vanish in exact arithmetic.
A symmetric position-only step is reversible even for the MLPs. All six
mean reversal errors were below 9e−18. The Jacobian test distinguishes
them. The potential's mean learned energy drift was 0.00582 while true
energy drift was 0.08497. Integration error and potential error both matter.

Only free isolated systems received these momentum tests. The
[separate fixtures](results/geometry/fixtures.json) transform unequal
masses, edge endpoints, momentum and external vectors with each point.
Leaving an asymmetric source fixed while rotating the rest gives a clear
failure. A sourced system needs exchange terms before SENTINEL can apply
a conservation test. Fixed walls are outside this implementation.

## Harmonic motion

Train amplitudes were 0.45–1.0. The larger-amplitude test used 1.3–1.8.
All models predicted 192 steps of length 0.1 from each initial state.
The table reports means over individual trajectories. Only the in-range
column uses the smaller amplitudes. Circular MSE is squared distance on
the unit circle, in [0,4]. Phase lag is the magnitude of the final winding
discrepancy. The frequency column divides that error by 19.2. All target
directions and winding paths were resolved here.

| Model | One-step RMSE | Rollout RMSE | In-range NRMSE | Larger NRMSE | Circular MSE | Lag (rad) | Frequency error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual, data only | 0.01813 | 1.417 | 0.2326 | 1.2896 | 1.8127 | 2.783 | 0.1449 |
| Residual, energy balance | 0.01813 | 1.418 | 0.2326 | 1.2907 | 1.8141 | 2.787 | 0.1452 |
| Residual, phase | 0.01857 | 1.433 | 0.2189 | 1.3045 | 1.8599 | 2.838 | 0.1478 |
| Hamiltonian, RK4 | 0.03315 | 1.569 | 0.1759 | 1.4416 | 2.0639 | 6.054 | 0.3153 |
| Lagrangian, RK4 | 0.01184 | 1.300 | 0.0514 | 1.1724 | 1.4449 | 2.550 | 0.1328 |
| Separable | 0.01261 | 1.368 | 0.0343 | 1.2348 | 1.5864 | 2.848 | 0.1484 |
| Separable, phase | 0.01296 | 1.391 | 0.0355 | 1.2564 | 1.6328 | 2.953 | 0.1538 |
| Action | 0.02275 | 1.496 | 0.0407 | 1.3609 | 1.9062 | 3.914 | 0.2039 |
| Action, phase | 0.02311 | 1.506 | 0.0400 | 1.3710 | 1.9294 | 3.977 | 0.2072 |

Every larger-amplitude mean NRMSE exceeded one. For context, a path that
predicts zero for every future state has state NRMSE one on each of these
nonzero references. This algebraic comparison concerns state error alone.
A zero-radius prediction has no defined phase. The smaller in-range errors
do not support useful extrapolation at this horizon.

| Model | Radial MSE | Angular MSE | True energy drift | Learned energy drift | Symplectic defect | Reversal RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Data | 0.00627 | 2.061 | 0.13167 | — | 0.00431 | 0.00343 |
| Balance | 0.00617 | 2.065 | 0.13023 | — | 0.00430 | 0.00341 |
| Phase | 0.00676 | 2.102 | 0.13911 | — | 0.00433 | 0.00359 |
| Hamiltonian | 0.00293 | 2.467 | 0.07071 | 1.72e−7 | 5.17e−8 | 0.00756 |
| Lagrangian | 0.00242 | 1.853 | 0.07358 | 8.53e−7 | 1.56e−8 | 1.63e−8 |
| Separable | 0.00319 | 2.035 | 0.08309 | 0.00108 | 4.42e−17 | 1.39e−17 |
| Separable, phase | 0.00354 | 2.091 | 0.08765 | 0.00107 | 4.30e−17 | 1.42e−17 |
| Action | 6.89e−30 | 2.337 | 4.48e−15 | 3.51e−15 | 6.99e−17 | 9.41e−17 |
| Action, phase | 5.94e−30 | 2.362 | 4.10e−15 | 3.21e−15 | 7.26e−17 | 1.05e−16 |

Radial and angular contributions add to coordinate MSE **within each
trajectory**. The square of a mean RMSE need not equal their sum after
averaging. True harmonic energy equals the supplied action. Staying on
the correct circle determines no speed. Hamiltonian and Lagrangian
derivatives are imposed, but the RK4 updates have no exact discrete
symplectic guarantee. Learned energies can have different scales. A small
change in a learned scalar cannot validate the physical energy.

### Exploratory angular speed audit

The [manual derivative calculation](examples/audit_action_speed.py)
uses the saved weights for `H(I)=I f(I)`. Each orbit has constant action,
so after t time units its exact signed lag in this model is
`t (f(I)+I f′(I)−1)` using predicted minus reference winding. In the
[confirmation](results/geometry/confirm/action_speed.json), the phase-trained
action model's mean speed changed from 1.00190 in range to 0.79284 at
larger amplitudes, against the true speed 1. All 120 seed–amplitude
pairs were slow, ranging from 0.58680 to 0.94409. The version trained
without phase loss also ran slow in all 120 pairs, averaging 0.79613.
Calculated phase drifts agreed with the archived rollouts within 9e−14
radians. This locates the discrepancy in the learned derivative. It does
not establish why optimization produced that derivative.

## Nonlinear and open systems

The remaining systems test the limits of the approaches. No action model
was used here. These are larger-amplitude state NRMSEs at the same budget.
The [estimates](results/geometry/confirm/evaluation/estimates.csv) and
[seed records](results/geometry/confirm/evaluation/per_seed.csv) include
the other diagnostics, including normalized one-step error.

| Law | Data | Balance | Phase | Hamiltonian | Lagrangian | Separable core | Separable with phase |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Duffing | 1.2488 | 1.2500 | 1.2502 | 1.5537 | 1.4350 | 1.5151 | 1.5219 |
| Pendulum | 0.3084 | 0.3083 | 0.3310 | 1.4383 | 0.6292 | 0.7479 | 0.7736 |
| Damped | 0.3824 | 0.3827 | — | — | — | 0.2409 | — |
| Driven | 1.2199 | 1.2199 | — | — | — | 1.2113 | — |

* **Duffing.** At in-range amplitudes the separable map attained 0.0483
  NRMSE. At larger amplitudes its mean true energy drift was 185.14 and
  learned energy drift was 0.00528. The phase version reached 202.75 and
  0.00526. These large errors are included in every reported mean.
* **Pendulum.** Every reference remained in libration. Two of 480
  Hamiltonian model views left the libration region. No other final model
  did so on these groups. Energy drift of 0.05168 for the Hamiltonian
  model was smaller than the data model's 0.07182 despite much worse
  state prediction. No evidence here covers the separatrix or rotations.
* **Damping.** The mean absolute residual in energy change minus cumulative
  work was 0.06254 for data, 0.06308 for balance and 0.04299 for the split
  map with supplied damping. The reference residual was 0.000266 from the
  sampled power quadrature. The lower state error for the split map at
  300 updates reversed at the shorter CPU prefix.
* **Driving.** Residuals were 0.08909, 0.08900 and 0.15282 respectively,
  with 0.000510 for the reference. The split map had a slightly smaller
  state NRMSE and larger work residual. Its forcing impulse was supplied.
  The residual networks saw the forcing clock. Neither open system received
  a conservation, time-reversal or ordinary symplecticity gate.

### Exploratory investigation of the Duffing extremes

After both stages were scored, we selected the largest absolute displacement
in each stage for each of the two separable models. This chose the same
initial view for each pair of models. These are **two starting states and
four fitted potentials**, selected for failure. They cannot estimate
the frequency of failure in a new population.

A separate NumPy implementation differentiated the tanh networks and
repeated all larger-amplitude paths of the two models. With step 0.1
the maximum coordinate discrepancy from the archived paths was below
1.2e−12. At steps 0.05 and 0.025, with the original sampling times,
the large excursions persisted. For each selected case, DOP853 integrated
the **learned** ODE with two tolerances. The maximum change on tightening
was below 3.1e−9. The final column is an outward-rounded lower bound
from [rational interval verification](GEOMETRY_ARCHITECTURE.md#sentinel-check-for-a-failure-of-confinement).

| Stage, model | Seed, amplitude | Peak abs(q), h=0.1 | h=0.05 | h=0.025 | DOP853 final q | Forward kinetic energy exceeds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pilot, separable | 102, 1.7950 | 30.624 | 30.467 | 30.429 | +30.416 | 0.8937 |
| Pilot, with phase | 102, 1.7950 | 30.553 | 30.398 | 30.360 | +30.347 | 0.9227 |
| Confirmation, separable | 204, 1.7662 | 26.812 | 26.739 | 26.721 | −26.715 | 0.5969 |
| Confirmation, with phase | 204, 1.7662 | 26.623 | 26.549 | 26.530 | −26.524 | 0.5887 |

For the two confirmation arms, the median true energy drifts across
480 dependent views were only 0.832 and 0.873. A few very large errors
strongly affected the means. Even at the finest step those means were
179.99 and 197.13. Smaller steps approached the wrong continuous dynamics.

For each selected potential, the lower bound on kinetic energy exceeds
1/2 everywhere along the initial direction of travel. The learned
continuous solution therefore moves at speed greater than one without
turning. From the same initial binary fractions the true Duffing energy is
strictly below 4.2444, the minimum needed to reach |q|=1.8. The true
solution is confined. This distinction holds independently of integrator
precision. See the [pilot](results/geometry/pilot/duffing_escape.json)
and [confirmation](results/geometry/confirm/duffing_escape.json) for
the initial states, checkpoint hashes, per-seed refinements and certificates.

## Exposure and computation

The first three columns below compare equal updates and equal numbers
of presentations. They correspond to 480, 2,400 and 4,800 presentations.
For springs the metric is larger-separation state NRMSE. For the harmonic
rows it is larger-amplitude circular MSE. Times are mean process CPU
seconds spent in optimizer updates over five confirmation seeds.

| System, method | 30 | 150 | 300 | CPU s at 300 | Prefix updates | Prefix CPU s | Prefix error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Springs, MLP | 0.9196 | 0.7187 | 0.6469 | 0.228 | 300 | 0.228 | 0.6469 |
| Springs, augmented | 0.9494 | 0.7328 | 0.7085 | 0.297 | 251 | 0.244 | 0.7144 |
| Springs, MessageGraph | 0.7402 | 0.6464 | 0.6240 | 0.396 | 164 | 0.215 | 0.6343 |
| Springs, PairwiseForce | 0.2623 | 0.1684 | 0.1666 | 0.337 | 200 | 0.224 | 0.1832 |
| Springs, directed | 0.3429 | 0.0798 | 0.0518 | 0.476 | 128 | 0.202 | 0.0949 |
| Springs, potential | 0.0956 | 0.0603 | 0.0412 | 0.792 | 86 | 0.231 | 0.0907 |
| Harmonic, data | 1.1617 | 1.8892 | 1.8127 | 0.326 | 300 | 0.326 | 1.8127 |
| Harmonic, phase | 1.1194 | 1.9474 | 1.8599 | 0.450 | 276 | 0.417 | 1.9098 |
| Harmonic, separable | 1.9889 | 1.9950 | 1.5864 | 0.966 | 98 | 0.313 | 2.0836 |
| Harmonic, separable with phase | 1.9948 | 2.0193 | 1.6328 | 0.996 | 105 | 0.345 | 2.0857 |
| Harmonic, action | 1.4716 | 1.8989 | 1.9062 | 0.820 | 150 | 0.425 | 1.8989 |
| Harmonic, action with phase | 1.4578 | 1.9292 | 1.9294 | 0.884 | 133 | 0.360 | 1.9246 |

The potential at 30 updates already had lower mean error than PairwiseForce
at 300. It costs more per update because fitting force labels requires
differentiating through a gradient. The harmonic data model's larger-scale
phase error was lower at 30 than at 300. Longer training need not improve
transfer. Repeated presentations test progress on the same training data.
A study of distinct sample counts would require independently varying the
number of unique training groups.

The [timing rule](results/geometry/pilot/budget.json) uses only pilot medians.
It changes both exposure and updates. The realized times differ, especially
for fast fits. Under this approximate CPU match, G1 and G2 still favored
the geometric models by 0.54361 and 0.53940. The potential's NRMSE
difference from the directed model narrowed to −0.00421 [−0.04765,
+0.04382]. P1 became +0.09716 [−0.00198, +0.17807] and P2 became
+0.00218 [−0.01204, +0.01797]. These intervals include zero.
For damping, the supplied-source model's prefix NRMSE was 0.56004 at
82 steps versus 0.38243 at 300 for data. The compute comparison is
sensitive to the hardware, process noise and prefix choice.

### Resource use

| Stage | Learned fits | Updates | Update CPU s | Sweep wall s | Peak training MiB | Scoring CPU s | Scoring wall s | Peak scoring MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot | 105 | 31,500 | 89.34 | 441.32 | 314.27 | 90.31 | 90.44 | 409.93 |
| Confirmation | 175 | 52,500 | 150.65 | 721.35 | 314.47 | 146.52 | 146.68 | 454.73 |

The sequential sweep starts a process per fit. Its elapsed time includes
startup, validation and checkpoint I/O. Scoring sums per-system timers.
Peak memory is a process high-water mark on Linux x86-64. It excludes
other processes and OS cache. All measured workers were below the 2 GiB
target. Windows performance has not been measured.

The residual maps have 722 parameters, or 770 with the driving clock.
The Hamiltonian, Lagrangian, separable and action maps have 697, 674,
672 and 673. On the harmonic system the first two took 1.993 and
2.216 update CPU seconds, respectively, at 300 steps. RK4 makes four
field evaluations per transition. The separable map uses two potential
gradients and the action model one scalar derivative. No training-time
analytical force oracle was provided to the graph predictor. Balance,
known source subflows, integration rules and action coordinates supply
different amounts of prior knowledge. Parameter count and update count
alone cannot equalize them.

## Numerical checks and replication

The 24 [FP64 fixture measurements](results/geometry/fixtures.json)
had maximum residual 8.89e−16 or less against 1e−10. Breaking the source
transformation produced normalized defects from 0.0656 to 0.840.
The worst guaranteed equivariance, symplectic and reversal checks across
both stages were 6.60e−16, 4.45e−16 and 3.24e−16 or smaller. These checks
use well-conditioned cases. Exact pullbacks, numerical Jacobians and
counterexamples exercise the chart rules. Singularities, unbound symbols
and external work have distinct scope checks.

For the spring reference, DOP853 integrates an independently assembled
edge sum. Oscillators use analytic formulas, including Jacobi elliptic
functions, checked against DOP853. Across both stages the largest coordinate
change under tolerance tightening was 4.49e−9 or less, below 1e−7.
Closed forms agreed with the tighter solutions within 5.60e−11. Independent
checks of all training and validation targets gave a maximum difference
below 1.75e−9.

| Known-law control | Larger-scale state NRMSE | Half-step NRMSE |
| --- | ---: | ---: |
| Springs, Verlet | 8.26e−4 | 2.06e−4 |
| Harmonic, RK4 | 9.27e−6 | 5.80e−7 |
| Duffing, RK4 | 7.77e−4 | 3.73e−5 |
| Pendulum, RK4 | 2.92e−6 | 2.17e−7 |
| Damped, RK4 | 5.19e−6 | 3.23e−7 |
| Driven, RK4 | 9.23e−6 | 5.77e−7 |

These controls use the actual laws. A reference scored against itself
has zero error by construction. The independent formulas and resolution
changes supply the checks.

* The [separate NumPy recount](examples/check_geometry_paths.py) uses a
  centered spring-force identity, a separate clock implementation and
  fixed-grid RK4 at 8 and 16 substeps. It checked 37,008 pilot and 76,800
  confirmation state-error records, including repeated views and checkpoint
  roles. Maximum state RMSE disagreement was below 2.71e−9. A separate
  implementation of the paired bootstrap agreed on all primary interval
  endpoints within 2.23e−16. The fixed-grid refinement is a supplementary
  check with a different resolution from the DOP853 reference.
* From a clean source archive of `2130013`, before the results commits, a
  single-process [replay](examples/replay_geometry.py) repeated all 280 fits
  on the same CPU stack. All 35 first-seed fits per stage stopped at update
  173 and resumed from disk. Every weight digest, validation curve, non-timing
  restart state, score digest and all 12 raw trajectory archives matched.
  Of 1,260 checkpoint files, 970 were byte-identical. The 280 final files
  carry timing records. Ten additional seed-201 snapshots had different
  serialization metadata after reloading, with identical deserialized
  contents. See the [pilot](results/geometry/pilot/replay.json) and
  [confirmation](results/geometry/confirm/replay.json) comparisons.
* This replay tests repeatability of the same code. The independent
  numerical work checks reference solutions and reported diagnostics.
  Neither adds new training replications or external experimental data.

### Engineering checks after evaluation

A code review found that some planar helpers accepted weighted graphs
even though the benchmark force callbacks assume unit edges. No registered
case used those inputs. Revision `8e9264b` added explicit scope checks
and `Particles.advance` for weighted, spatial or sourced problems.
After this change both stages were scored again from the released raw
archive and original locks. The ten CSVs and two reference records matched
byte for byte. All 12 path files and both score digests matched. The
original measurements and timing records remain the published results.

A [clean Linux check](results/geometry/validation.json) passed 629 tests,
Ruff lint and formatting, package dependencies and an installed-wheel
test outside the checkout. PowerShell 7.4 on Linux parsed the ten
command blocks. The smoke, archive and replay checks used an existing
Linux Python environment. Windows execution remains untested. The
CPU workflow includes the three-update smoke and checkpoint checks.
Full studies are separate from CI.

## Next discriminating experiments

1. Reserve new spring laws and group keys. Cross the radial function,
   neighborhood features and conservative construction while matching
   total force evaluations. Test a fixed asymmetric field separately
   from a transformed family of fields.
2. Compare a coercive potential with a bounded correction against the
   current tanh-only model. Preregister orbit confinement and the tail
   of energy error, plus the same mean endpoint. Verify both the true
   and the learned vector fields before attributing error to a stepper.
3. Separate frequency estimation from phase-weight selection. Vary the
   training horizon and initial amplitude range on fresh groups, measure
   `dH/dI` directly, and compare at equal state evaluations. Keep a
   supplied constant-speed control separate from learned predictors.

The [roadmap](ROADMAP.md#geometric-reasoning) covers intrinsic dynamics
and proof search. No external provider was changed and no release was made.
