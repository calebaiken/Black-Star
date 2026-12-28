# Geometric reasoning 1 · preregistration

This is a new study on `research/geometric-reasoning`. The [clean baseline](results/geometry/baseline.json)
at `50891cd6e19b987e50920cf1b3456f8da75c6381` includes the open stack
#1 (SENTINEL), #2 (transfer and mechanics), #3 (Academy II) and #4
(repeated measurements). Its 453 tests passed before implementation.
The earlier studies motivated the questions. No earlier test set supplies
a training or evaluation row here. Existing records and branches stay intact.

Commit `8e81dba` freezes [configuration](configs/geometry.json), [integer generator](blackstar/geometry/design.py),
[partition hashes and schedules](results/geometry/design/index.json).
The model implementations precede this protocol. Commit the trainer and
scorer before running the pilot. Only the smoke partition may be used
to debug the pipelines. Record the three pilot fits per cell, then freeze
the CPU budgets from timings alone. Lock all five confirmation seeds and
checkpoint digests **before** scoring their test groups. Do not change any
settings based on test performance. Retain first scores. Mark later checks
as exploratory. Public, deterministic split commitments are auditable.
No outside blinding or hidden generator is claimed.

## Questions and decision rule

The five **confirmation** seeds are the unit of training replication.
For each comparison subtract the second method from the first, pair by
seed and physical group, then average. Smaller is better. A strictly
negative mean supports the specified direction on this sample. A tie,
a reversal or an unresolved primary endpoint fails to support it.
Report every sign and interval. No significance or population claim follows
from this rule. No winner is selected and no seed or failed trajectory can
be dropped to improve the score.

| Question | System and split | Contrast | Primary endpoint over free rollout |
| --- | --- | --- | --- |
| G1 Does an invariant potential improve scale transfer? | Springs, larger separations | potential − message | state NRMSE |
| G2 Does the directed equivariant model improve it? | Same | equivariant − message | state NRMSE |
| G3 Does differentiating the potential reduce spurious net impulse? | Same | potential − equivariant | mean norm of total momentum drift |
| P1 Does adding phase loss improve the residual map? | Harmonic, larger amplitudes | phase − data | mean squared unit chord |
| P2 Does it help the separable map? | Same | symplectic_phase − symplectic | mean squared unit chord |
| P3 Does a supplied action chart preserve true energy better? | Same | action_phase − phase | mean absolute true energy drift |

G3 and P3 are structural expectations, independent of prediction quality.
Also report state and phase scores for both. The simple central force,
augmentation, action without phase loss, alternative integrators, nonlinear
and open oscillators, other endpoints, ID, size, intermediate checkpoints
and CPU sensitivity are prespecified secondary checks.

## Populations and units

All systems are dimensionless. The Cartesian position, speed, momentum,
mass and time scales are one. Radians measure angles. One train/validation
catalogue and one separate test catalogue per stage. Draws and labels are
shared by every seed in that stage. Training reads only the development
file and minibatch indices. Reference solvers never enter the predictors.
The test file is used during split audits and scoring. All training sets
are synthetic.

* **Springs** have 2–8 particles in a free plane. For every unordered pair
  of distance r the potential is `0.2 r² + 0.025 r⁴`. Thus the force on i
  is the sum of `(0.4 + 0.1 r²)(q_j − q_i)`. No drag or external source.
  Initial momentum components lie in [−0.32,0.32], masses in [0.7,1.4].
  All methods predict force using positions and graph size. All use the
  same measured masses in the canonical kick–drift–kick integrator.
* Train on 96 configurations at each of n=2,…,6. Validation has six per n.
  ID and the primary OOD test each have eight per n. The ID pair-distance
  RMS range [0.55,1] changes to [1.35,1.85] in OOD. A separate ID-scale size
  test has 20 each at n=7,8. Six more per n=2,…,8 are reserved solely for
  transformation consistency. Shape tests and transformation tests have
  different denominators. Packed baselines have unused slots in training.
* Exclude any repeated sorted multiset of squared distances using exact
  integer coordinates, independent of masses, momenta and labels. Any
  translation, orthogonal transformation and relabeling preserves this key.
  It can overexclude distinct configurations. No claim of disjoint entire
  dynamical trajectories follows.
* **Oscillators** use (q,v), unit mass. Conservative accelerations are
  −q, −q−q³ and −sin(q). The damped and driven harmonic cases add −0.2v
  and 0.3 cos(2t), respectively. Use the existing
  [initial conditions](blackstar/guidance/mechanics.py) with one random
  phase and its three quarter-turn offsets. One start time per group for
  driving, uniform on one drive period. Conservative starts share turning
  amplitude. Pendulum targets stay in libration with amplitude below 1.8.
* Train on 120 amplitude groups in [0.45,1], validate on 12 more. ID and
  OOD each have 24 groups. OOD uses [1.3,1.8]. Exclude the historical
  quarter-unit amplitudes and all repeated radii even across stages.
  A group is reused across all five oscillator systems. For open systems
  this is an initial-state grouping only. The harmonic action is unavailable
  for the other systems. No global phase coordinate is assumed.
* The three-step smoke configuration uses separate small catalogues. The
  pilot and confirmation stages have disjoint groups but reuse each system
  law. Do not pool seeds across stages or treat the five systems as IID.

## Input, structure and exposure

Pilot seeds 101–103 and confirmation seeds 201–205. Use single-thread
PyTorch CPU, FP64 after seeded default initialization, the existing
[fit loop](blackstar/training.py), AdamW at constant 0.004, default weight
decay, clip 1, batch 16, 300 updates. Validation every 30 updates. No early
stopping. Last weights alone determine primary results. Exactly ten passes
over 480 inputs per fit, 4,800 presentations. The 35 learned cells per
seed give 105 pilot and 175 confirmation fits. Run sequentially. No neural
training on the held-out splits.

* Each graph batch has one n. Use coordinate MSE against force labels.
  All six models receive the same batches. The packed MLP sees padded
  positions and occupancy. The augmented MLP begins at identical weights
  and replaces each batch with one frozen random rigid motion and permutation,
  transforming forces as vectors. It sees no extra labels. MessageGraph uses
  complete adjacency. PairwiseForce imposes antisymmetric radial messages.
  The two new networks share starting scalar networks and distances.
  One uses directed coefficients, the other differentiates a sum of
  invariant edge energies. Neither gets the spring coefficients.
* Every oscillator method receives the same four successive coordinate
  targets and rolls out from the same initial state without teacher forcing.
  Base loss is the mean of squared coordinate errors over all four steps.
  Balance adds 0.2 times mean squared local energy change minus work,
  **squared after subtraction**, using the true energy and trapezoidal
  exchange. Phase adds 0.2 times the sum of mean squared radius error and
  mean squared unit chord on defined angles. Unit radius is the fixed
  normalization. All three residual nets start identically.
* HamiltonianNet and MechanicalLagrangian use RK4. SymplecticStep has a
  supplied separable unit-mass kinetic law. The action model supplies
  `I=(q²+p²)/2` and rotates by `h dH(I)/dI` using a learned scalar H.
  Symplectic and action comparisons each have paired starts with and
  without phase loss. Only the harmonic study gets action models.
  Damped and driven comparisons use data, balance and the existing split
  symplectic core with **known source subflows**. The driven residual models
  receive the forcing clock. These inputs differ in physical knowledge.
* Check actual ordered batches, settings, parameter counts and initial
  hashes. Compare steps 30, 150 and 300 on the OOD endpoint as a sensitivity
  to presentations. Validation curves use the fixed development split.
  Repeated passes measure efficiency per presentation, not a new-data curve.

## Compute sensitivity and safety

Use process CPU time between sampling and completion of an optimizer
update, excluding validation, checkpoint I/O and startup. Log sums, elapsed
fit time and peak worker memory separately. For each system take the
median pilot CPU sum for each method. Let B be the minimum of those medians
for that system. Save a secondary snapshot at `round(300 B / median)`,
clamped to [1,300], for each confirmation method. These are prefixes
of the same fits. Compare their OOD endpoints, realized CPU and exposure.
This estimates a common compute budget. It does not match both compute
and updates or account for all operating-system noise. No pilot accuracy
enters the rule. Target worker memory below 2 GiB. Halt at a measured
3 GiB. Use resumable last checkpoints, immutable published records and
fresh output paths. Report interruptions.

## Endpoints and independent checks

The one-step error is the first transition. Free rollout excludes the given
initial state. Use 80 steps of 0.04 for particles and 192 of 0.1 for
oscillators. Compute RMS over all coordinates and times within a trajectory,
then average per-trajectory values. Normalize by corresponding reference
RMS with floor 10⁻¹². Aggregate four clock views before comparing groups.
Graph state is the concatenation of positions and momenta. Also measure
initial force RMSE, net force and torque, true energy, momentum and angular
momentum drifts, and learned energy drift for the potential model. Use
absolute changes from the initial value, Euclidean norm for momentum,
averaged over future times. Include kinetic energy with the actual masses.

* For oscillators report the additive radial and angular contributions
  to coordinate MSE of [the earlier diagnostic](blackstar/guidance/phase.py),
  plus the dimensionless squared unit chord in [0,4]. If target radius is
  ≤10⁻⁶ phase is undefined. On defined targets a missing prediction costs 4
  in evaluation. Training masks undefined angles. Record coverage.
* Use `arg(q − i v)`. Sum principal successive increments. Flag an unresolved
  path if any radius is ≤10⁻⁶ or any absolute increment reaches π/2.
  Report signed and absolute final phase discrepancy and absolute discrepancy
  divided by duration in radians per time. This is a geometric, finite-time
  frequency estimate. Sampling cannot rule out hidden full revolutions.
  Do not interpret dissipative or forced winding as a natural frequency.
* Report true mechanical energy change separately from the learned energy
  where one is defined. For open systems use cumulative work or dissipation
  residuals with the trapezoidal power rule. No ordinary energy or
  symplecticity gate there. For pendulum track departures from the true
  libration range (energy ≥2 or |q| ≥π). For the harmonic model track
  absolute action change. Integrator drift alone cannot validate a Hamiltonian.
* On closed systems evaluate a one-step Jacobian at each start using FP64
  autograd. Report `||Jᵀ Ω J − Ω||F / ||Ω||F` and RMS of `R F R F(z) − z`
  with momentum reversal R. A reversal test concerns the target symmetry
  even for unconstrained maps. HNN plus explicit RK4 has no exact discrete
  symplectic guarantee. The single-degree learned constant-mass velocity
  convention differs by a constant scaling from learned momentum.
* On the independent symmetry panel compare transformed force predictions
  with transformed original predictions. Measure RMS defect and divide by
  original force RMS floored at 10⁻¹². Test translation, rotation, reflection,
  permutation and their composition separately. Transform momenta, scalar
  masses, both edge endpoints and any external forces consistently. Check
  one-step state consistency too. These are paired views, never new draws.
  Only free boundaries are supported. Include asymmetric source and invalid
  assumption fixtures outside the training grid.
* Require ≤10⁻¹⁰ normalized defect on well-conditioned deterministic FP64
  equivariance fixtures and the same ceiling on applicable guaranteed
  Jacobian and reversal fixtures. This is a numerical screen above the
  FP64 resolution of these small arrays. Verify metric pullbacks against
  independent symbolic and numerical derivatives. Reject chart singularities.
* Use exact harmonic motion and independent DOP853 references with tolerance
  pairs (10⁻¹²,10⁻¹⁴) and (10⁻¹⁰,10⁻¹²), tightening maximum coordinate
  change ≤10⁻⁷. Use an independent edge sum for the spring reference.
  Include known-law numerical controls, refinement of the reference or
  classical step, and explicit balance diagnostics. Check development
  targets independently. Do not count analytic controls as learned solutions.

## Analysis and publication

Retain every individual seed and group, including failed checks. Provide
arithmetic means, sample SD across paired seeds and paired differences.
For the main comparisons use 4,000 paired bootstrap draws (NumPy default
generator, seed 70019). Draw training seeds with replacement and independently
draw physical groups with replacement, stratifying particles by n.
Use the same group sample for all drawn seeds and both arms. Resample each
amplitude with all four views. Report percentile endpoints 2.5% and 97.5%.
Fixed-system intervals cannot quantify uncertainty over physical laws.
The small seed count, shared training data and public design restrict
inference. Do not make population or multiplicity-adjusted claims.

Use explicit undefined values for unresolved secondary diagnostics and
report coverage. No incomplete primary comparison may be declared positive.
Archive compact tables and hashes in Git and raw checkpoints elsewhere.
Do not infer general reasoning or discovery of a physical law from these tests.
