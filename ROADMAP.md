# Roadmap

## 0.1 · Genesis (implemented)

Causal decoders, mechanics networks, PINN, operator and equation library. The five paired oscillator runs remain in `results/oscillator.json`.

## 0.2 · Foundations (implemented)

Scientific tokens, typed SI quantities, Academy generators, deterministic verification,
two from-scratch Nano pilot runs, four additional neural architectures, oscillator loss
ablation and Duffing controls. See the [pilot record](EXPERIMENTS.md).

## 0.3 · Dynamics (experimental release)

Resumable training, Academy v2 generators, frozen transfer partitions, paired
curricula and rotary decoder studies, physical architectures, fifteen benchmarks,
loss ablations, domain-aware reports and local NEXUS requests are implemented.
See [the evidence and scope](RESEARCH.md) and [machine-readable state](PROJECT_STATE.json).

## 0.4 · Verification (implemented)

Bounded stepwise verification, solution sets and domain obligations, physical
balances, NEXUS v2 contracts and a procedurally blinded challenge are available.
See [verification evidence](VERIFICATION.md) and the [baseline audit](AUDIT_V03.md).
Independent authors and new expression structures are needed for stronger tests.

## 0.5 · Mathematical Transfer (implemented and evaluated)

[Five-seed transfer and curriculum studies](GENERALIZATION.md) separated
input reading, multiplication, decrement, rendering and verification.
[Matched mechanical studies](DYNAMICS_GUIDANCE.md) measured objective
conflict and rollout error. [Numerical studies](BENCHMARKS.md) added
adaptive and spectral references, parameter shifts and operator calibration.
Local NEXUS can explain every attempt in a verified derivative request.
These branch milestones remain subject to review.

## Academy II · research extension (implemented and evaluated)

[Three paired seeds](ACADEMY_II_REPORT.md) compare four orders of the same
batches, syntax exposure, trace budgets, independent arithmetic practice
and learned token roles. Shuffling outperformed strict ordering on held-out
parameters in every Small pair. All direct decoders failed at degrees 7–9.
[Run the CPU study](ACADEMY_II_REPRODUCTION.md). This branch carries no
new release designation.

## Academy II follow-up · implemented and evaluated

The [210-fit follow-up](ACADEMY_FOLLOWUP_REPORT.md) paired four orders
under two constant rates and a cosine schedule. Both panels showed a
strict-order deficit. The comparison also tested swapped roles, masked
input reuse, hidden field errors and exact rounding margins. It found
one changed integer on a misread input, with no change to correctness.
[Reproduce the results](ACADEMY_FOLLOWUP_REPRODUCTION.md).

Next, hold the final practice time for each family fixed while varying
its early order. Include a common interleaved final block. Compare
forgetting just before and after that block. Require transfer on new
mathematical groups at the same budget.

## Geometric reasoning

The [first comparison](GEOMETRIC_DYNAMICS_REPORT.md) is implemented,
tested, evaluated and repeated on the same CPU software stack. It uses
local geometric representations, two new Euclidean force graphs, a
harmonic action map and a phase-aware training objective. New groups of
initial conditions test extrapolation within a physical law. Learning
on a sphere or across physical laws remains an open question.

## Geometric and compositional research · evaluated

[Studies A–F](COMPOSITION_REPORT.md) test structured reading, primitive
arithmetic, coercive potentials, harmonic rate objectives, interaction
graphs, round geodesics and a finite search policy. The reader and graph
follow-ups used new commitments after earlier failures. These data now
serve as regression cases. See [the derivations](COMPOSITION_ARCHITECTURE.md)
for the operations and physical restrictions supplied in each arm.

### Next experiments

Use new frozen groups and budget-matched controls. Each of the following
comparisons could change the scientific interpretation.

1. **Learn the power location.** Compare an oracle address, a supervised
   pointer, a latent pointer and a second global pass. Use two powers with
   conflicting offsets and unseen nesting. Keep the encoder, candidate
   contexts, compute and copied labels matched. Measure location accuracy,
   both operation choices and verified derivatives separately.
2. **Disentangle arithmetic redundancy and rounding.** Add one nuisance
   operand at a time with independently crossed signs and scales. Track
   coefficient error and decisions at half-integers against exact evaluation
   of the learned weights. Test practice order only on a development task
   where the chosen readers are away from the accuracy floor.
3. **Separate confinement from force accuracy.** Hold out a restoring
   law outside the quadratic and quartic span. Compare matched size,
   partial basis misspecification, constrained correction, true force
   and refined integration. Test the force and the energy envelope
   independently. On clocks compare amplitude-independent and learned
   rates on a genuinely nonisochronous family using observed periods.
4. **Identify the interaction law.** Add a short observation prefix
   for laws indistinguishable at an initial state. Use a hidden switch
   between pure attraction and a repulsive core. Contrast signed,
   positive and potential-gradient models. Measure true energy, force
   error, virial and rollout error at equal evaluations and CPU time.
5. **Test search difficulty.** Use independently authored goals requiring
   different first moves from the compact teacher. Vary the node and
   call caps independently. Compare direct deterministic orders and
   learned ranking with all failures retained. Include genuinely
   conditional steps with unresolved domain restrictions.

### Longer geometric programme

Use a fresh protocol and test catalogue for each extension. Keep a
known-geometry control separate from any learned metric.

| Stage | Experiment | Required control or reason to abstain |
| --- | --- | --- |
| Configuration-dependent mechanics | Learn a smooth positive definite metric after fixing scale and coordinate gauge. Compare to the tested polar and spherical metric controls. | Test momentum and acceleration in overlapping charts. Require well-conditioned solves. Compare adaptive or implicit integration with the supplied chart RK4 reference. |
| Intrinsic dynamics | Extend free S¹ and S² controls to learned tangent dynamics and then torque-free SO(3). | Track geodesic distance, tangency, norm, determinant and orthogonality. Test antipodes and chart changes. Represent equivalent quaternion signs as one attitude. |
| Chart-independent inference | Declare base point and transition maps. Predict the same trajectory in overlapping charts and transform vectors, covectors and metrics at each point. | Check overlap identities, transformed derivatives and invariant lengths. Abstain outside overlap. Transport between distinct points requires a connection and a path. |
| Tensor calculus and curvature | Add typed covariant derivatives, Levi-Civita connection and an explicit curvature sign convention. | Require vanishing plane curvature even in polar coordinates and Gaussian curvature 1/R² on a sphere. Test the non-tensorial connection law and index symmetries. |
| Guided proof search | Have a small network rank legal tensor identities or coordinate steps. SENTINEL checks each step and returns remaining domain obligations. | Compare against a fixed search order at equal proof checks. Use independently authored valid and corrupted derivations. Keep unsupported expressions separate from counterexamples. |
| Lorentzian and GR checks | Introduce signature, causal class, time orientation and units before extending the Schwarzschild pilot. | Check Minkowski boosts, proper time, null limits, and pericenter advance against independent quadrature. Separate coordinate singularities from curvature. Refuse Euclidean norm assumptions on indefinite metrics. |
| Optional research clients | Design versioned, local adapters for Clanker-Research and Polyloquy through NEXUS, once separately authorized. | Return model or algorithm identity, frame, units, assumptions, certificate status, residuals and unsupported cases. Require contract and malformed-input tests before any deployment decision. |

## Latent prediction · implemented and evaluated

[Three registered studies](JEPA_REPORT.md) compared a training-only
predictor with parameter, gradient and target-alignment controls.
No setting met the full benefit criterion. Keep the optional weight at
zero by default. Resolve the following questions on fresh groups before
expanding this line of work.

1. Compare amplitude retention and phase readability at matched encoder
   gradient norms. Include shuffling and the original work or energy loss.
2. Use the [frozen-encoder diagnostics](JEPA_PHASE_AUDIT.md) on new
   groups. Test whether reducing COSMOS reconstruction error under
   matched decoder updates also reduces the free trajectory gap.
   Record radius attenuation and missing winding.
3. Evaluate predictor horizons against persistence on development orbits.
   Vary neighboring particles while fixing local edge features.
4. Change the number of joint examples on new, balanced expression
   templates with several competing power nodes. Measure both switch
   decisions and independently checked derivative success.

## Structure and identification · trained and evaluated

The [new studies](AUTONOMOUS_INTELLIGENCE_REPORT.md) tested competing
power sites, intermediate exposure counts, measured law histories,
matched encoder gradients, reconstruction, horizon, geometric transport
and longer checked proof paths. Preserve the [first outcomes](results/autonomy/overview/primary.md).
The [occurrence study](AUTONOMOUS_OCCURRENCE_REPORT.md) then separated
operator position from access to local states. Further experiments need
fresh groups and commitments.

1. Hold upward message passing fixed and vary which stored node states a
   decoder may query. Test the STOP weight on independent training sets.
   Measure syntactic inactivity and semantic cancellation separately.
2. Choose a probe that separates still-compatible force laws. Compare
   passive and active observations at fixed measurement and noise budgets.
   Include errors in states as well as forces.
3. Keep the predictive auxiliary disabled. Cross frozen and trainable
   encoders with residual, rate-only and radius-preserving rollouts.
   Require better phase with an explicit amplitude criterion and compare
   with zero prediction.
4. Measure chart consistency and independent scale recovery with nonzero
   tangential acceleration. Include projection-only baselines before
   exploring wider metric or curvature families. Keep indefinite signatures
   separate from positive-definite Riemannian tests.
5. Increase held-out proof motif diversity and teacher depth. Compare
   verification calls and node expansions at matched ceilings, retaining
   both edit-distance and common-subtree controls.

## Research priorities

1. **Transfer.** Test learned locations and operation ordering on new
   mathematical families. Require paired evidence for a benefit before
   increasing model size. Preserve deterministic controls.
2. **Verification.** Have an independent evaluator write and withhold
   derivations. Specify the branch, variable dependencies, units, expected
   directions of implication and proof obligations first. Include
   underdetermined and unsupported claims. Compare decision errors and
   coverage at the same resource limits. Preserve all first results.
3. **Physics.** Test phase-sensitive multi-step losses against energy-only
   guidance, matching true force evaluations as well as updates. Freeze
   additional systems before fitting a diagnostic for harmful guidance.
   Reserve separate frequency and noise regimes for calibration stress
   tests and measure simultaneous coverage, interval width and abstentions.
4. **Local provider.** Test schema negotiation and checkpoint compatibility
   across subsequent versions. Evaluate routing cost and answer quality
   against fixed dispatch. Any Polyloquy connection needs a separate project
   decision. The current provider operates locally.

## Physics applications

These are proposed next tests unless a [pilot](PILOT_PROTOCOL.md) is named.
Build classical references first. Refine time, space or quadrature until
reference changes are small relative to the effect of interest. Separate
fit, calibration and evaluation cases by physical parameters and random draws.

| Application | Starting model and control | Next test and failure criterion |
| --- | --- | --- |
| Schwarzschild geodesics | Bound equatorial pilot in G=M=c=1. Orbit ODE and independent radial-cycle quadrature | Sweep distance from p=6+2e. Report pericenter error, invariant drift and nonclosing cycles separately. Require convergence near turning points. |
| Relativistic particle dynamics | Massive charge in prescribed electric and magnetic fields. Use kinetic momentum and SI units | Check zero-field drift, uniform-field gyrofrequency, subluminal speed and signed electric work. Compare adaptive Lorentz integration and a relativistic Boris step under refinement. |
| Effective gravitational potentials | Timelike Schwarzschild potential (1−2M/r)(1+L²/r²) and Newtonian weak-field limit | Locate circular orbits by stationary points. Verify the stability change at r=6M with radial perturbations and energy error. Distinguish proper time and coordinate time. |
| Klein–Gordon fields | Periodic free field with c=ℏ=1. Compare Fourier evolution to a time-centered finite-difference solver | Check ω²=k²+m², massless limit, CFL stability, phase and integrated field energy under grid refinement. |
| Quantum tunneling | One-dimensional finite square barrier with prescribed incident momentum distribution | Compare wave-packet flux to transfer-matrix transmission averaged over that distribution. Track reflected, transmitted and residual mass and boundary reflections before quoting transmission. |
| Ising models | Periodic 2D ferromagnet at zero field, k_B=1. Enumerate a small lattice exactly | Check Boltzmann weights and detailed balance against sampled moments. Use autocorrelation-aware errors and multiple lattice sizes before any critical-temperature claim. |
| Synthetic detector waveforms | Digitized pulse pilot with known charge, onset, baseline and noise | Add synthetic timing jitter and correlated baseline drift. Split by pulse shape. Report timing and charge bias and false alarms on displaced single pulses. |
| Synthetic muon decay | Gated exponential plus uniform accidentals pilot, truth 2.2 μs | Vary background, dead time and timing resolution. Fit nuisance parameters and check profile-interval coverage and bias across independent batches. |
| Synthetic scintillator and PMT response | Two-time-scale response pilot with a second-pulse stress test | Add Poisson photoelectrons, transit-time spread, gain fluctuations and saturation. Test recovery of deposited charge and pulse multiplicity against event truth. |

All detector work here uses synthetic data. Record the response, trigger,
selection cuts, noise units, ground truth and generator seed with each
experiment. Treat resolution bias, model mismatch and statistical error
separately. No unpublished measurements enter this plan.
