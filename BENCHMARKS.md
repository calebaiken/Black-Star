# Controlled dynamics and fields

Run `python -m blackstar benchmark all --output runs/physics-replica.json` from the
root. The [implementation](blackstar/benchmarks.py) generates its own float64
data. [Measurements](results/physics.json) include per-method elapsed seconds,
parameter counts, interpolation and extrapolation errors and diagnostics.

The separate [geometry benchmark](GEOMETRIC_REASONING_PROTOCOL.md)
measures larger-separation and held-size spring dynamics, symmetry
defects and 192-step oscillator rollouts. Its [reference and cost checks](GEOMETRIC_DYNAMICS_REPORT.md)
use independent DOP853, closed-form solutions and step refinement.
Run it with the [dedicated commands](GEOMETRY_REPRODUCIBILITY.md).
The historical benchmark command above is unchanged.

The [identification studies](AUTONOMOUS_INTELLIGENCE_PROTOCOL.md)
ask which interaction could explain measured states and forces. Shared
initial conditions distinguish one-frame ambiguity from evidence in
longer histories. The same grid checks free latent forecasts against
re-encoded truth and geodesic predictions on a second coordinate chart.
[Results](AUTONOMOUS_INTELLIGENCE_REPORT.md) report discrepancies against
DOP853, analytic limits, independent potential gradients, energy or work
balance and finite integration failures. These are separate opt-in CPU
experiments.

## Information and budgets

All units are dimensionless. Let a be the family parameter. Use 24 evenly spaced
training values .2–.9, eight interpolation values .23–.87, and eight unseen
values 1.05–1.35. Fit a separate map from a to the entire flattened output for
each system. Affine and cubic least squares use the same pairs as a two-hidden-layer
tanh network of width 24, seed 7, 100 full-batch Adam updates at .01. Complex
targets supply real and imaginary channels. Mechanistic controls receive the
equations and initial conditions. Fitted predictors only receive a. This tests
parameter interpolation and extrapolation within one solution family per system.
It cannot establish general operator learning. One CPU thread, timings include
fit and prediction for regressors, prediction for solvers. Import and process
startup times are excluded. Optimizer initialization can affect the first timing.

## Mechanics

Sample t=0,.1,…,3.2. Initial (q,v)=(a,0) unless specified. Unit mass,
unit linear natural frequency and radians. State order is positions then velocities.
Euler and explicit RK4 receive the vector field. Kick-drift-kick Verlet applies
only to separable autonomous unit-mass systems.

| System | Law, reference and physical checks |
| --- | --- |
| Harmonic | q″=−q. Exact a cos(t). Phase from arg(q+iv) relative to the reference. |
| Damped | q″=−q−.2v. Exact a exp(−.1t)[cos(wt)+.1 sin(wt)/w], w=√.99. Energy rate −.2v². |
| Driven | q″=−q+.3 cos(2t). Exact (a+.1)cos(t)−.1cos(2t). Energy rate .3v cos(2t). |
| Duffing | q″=−q−q³. Add q⁴/4 to harmonic energy. |
| Pendulum | q″=−sin(q), potential 1−cos(q). |
| Double pendulum | Equal unit masses, lengths and g. Absolute angles q,r from downward vertical, velocities u,v. Start (a,a/2,0,0). Mass matrix [[2,c],[c,1]], c=cos(q−r). Right side [−2sin q−v²sin(q−r),−sin r+u²sin(q−r)]. Energy u²+v²/2+cuv−2cos q−cos r. |
| Gravity | Relative two-body coordinates with G(m₁+m₂)=1, q″=−q/‖q‖³. Circular radius R=1+a, start (R,0,0,1/√R). Exact angle t/R^(3/2). Track specific energy and scalar angular momentum. Center-of-mass motion is eliminated. |

For Duffing and both pendula the reference uses explicit midpoint integration
at h, h/2 and h/4 with successive Richardson factors 4 and 8 to cancel second-
and third-order terms. Halving h from .025 changed any coordinate by at most
3.57e−8, 5.93e−10 and 1.79e−8 respectively. Independent RK4 refinement is tested.
These solvers share the vector field. Small integration differences alone cannot
validate an incorrect field. Balance MAE compares E(t)−E(0) to integrated power
using trapezoidal samples. Even exact damped and driven solutions show quadrature
errors of .000113 and .000383 on the extrapolation grid.

A separate high-energy check uses eight starts a=2.4–2.8 over 50 time units.
RK4 steps .025 and .0125 give raw state RMSE 1.15e−9 over the first second and
10.12 over the last. Angles are unwrapped. Mean |u| is .961 versus .963 and
mean cos(q) .191 versus .221. This sensitivity does not prove chaos, convergence
of invariant statistics or trajectory fidelity.

## Fields and quantum states

Evaluate at t=.4. Use 64 uniform intervals and compare with 32. Real periodic
fields have domain [0,2π) per axis. Centered differences, conservative flux for
Burgers, first-order system for the wave equation and RK4 steps ≤.2 Δx² provide
an independent numerical control. Every raw RMS discretization error decreased
by more than a factor of three from 32 to 64 in this run.

| System | Reference including initial and boundary data |
| --- | --- |
| Heat | uₜ=uₓₓ, u=a sin(x) exp(−t). |
| Wave | uₜₜ=uₓₓ, u=a sin(x) cos(t), initially at rest. |
| Burgers | uₜ+uuₓ=.1uₓₓ. Cole–Hopf with b=.5a exp(−.1t), u=.2b sin(x)/(1+b cos(x)), positive denominator in tested range. |
| Heat 2D | uₜ=Δu, u=a sin(x) cos(y) exp(−2t). |
| Stationary | Periodic Schrödinger eigenmode exp(ix)/√(2π), constant potential a, E=.5+a. Track the discrete Hψ−Eψ residual. Varying a changes only global phase, so aligned RMSE alone is uninformative. |
| Box | Zero endpoints on [0,π], V=0 inside. Superpose normalized sine modes 1,2 with weights (1,a)/√(1+a²), energies .5 and 2. |
| Quantum oscillator | V=x²/2. Ground state π^(−1/4) exp(−x²/2) and first excited state √2 x times ground state, same normalized weights as box. Energies .5 and 1.5. |
| Free packet | V=0, ψ=π^(−1/4)(1+it)^(−1/2) exp[−(x−at)²/(2(1+it))+ia(x−at/2)]. |

Use iψₜ=−ψₓₓ/2+Vψ with ℏ=m=1 and factors exp(−iEt). Approximate the infinite
line by a periodic grid [−10,10) for oscillator and packet. Tails are small at
this horizon. Discrete norm uses Δx Σ|ψ|². Multiply each prediction by the phase
of its inner product with the reference before scoring. Never renormalize away
norm errors. Box endpoints are checked separately. The closed forms and grid
refinements are specific to these potential, horizon and mode choices.

## Verification cross-check

The [adaptive integration audit](AUDIT_V03.md) compares each mechanical
reference here to an independent NumPy right-hand side integrated by SciPy
DOP853 with two tolerance pairs. [SENTINEL v3](VERIFICATION.md) adds explicit
applicability, signed exchanges, sampled balance and refinement reports. Its
[paired challenges](results/v04/verification_blind.json) are tests of the
checker. They do not score predictive dynamics.

## Extended evidence

The [protocol](VALIDATION_PROTOCOL.md), [settings](configs/validation.json)
and [reproduction commands](REPRODUCIBILITY.md) cover additional tests.
[Dynamics guidance](DYNAMICS_GUIDANCE.md) reports 455 learned mechanical fits,
adaptive reference checks and the separation of phase from amplitude error.
All results below are synthetic. They use the dimensionless units above
except for the detector simulations.

### Grid and time convergence

For the four real fields and four quantum cases, take a=.35,.75,1.25 at t=.4.
[Raw errors](results/v05/numerical.json) start at 16 intervals. Compare the
closed forms above with centered differences and periodic Fourier propagation.
Viscous Burgers uses two-thirds truncation and RK4 for the spectral comparison.
Order is log₂(error at 64 / error at 128). We leave order undefined near
roundoff. These low-mode fields favor Fourier methods.

| Field | Finite difference RMSE at 128 | Order | Spectral RMSE at 128 |
| --- | ---: | ---: | ---: |
| Burgers | 2.257e−6 | 1.990 | 5.19e−14 |
| Heat | 3.295e−5 | 2.000 | 1.08e−16 |
| Heat 2D | 3.124e−5 | 2.000 | 8.07e−17 |
| Wave | 9.571e−6 | 2.000 | 2.13e−16 |

The coarse Burgers spectral result at 16 points (2.34e−4) actually had higher
error than finite differences (1.19e−4). At 128, changing the time step
alone changed the solution by 4.87e−14 RMS. A single grid can reverse the
ranking.

For quantum problems the new state error retains the complex phase. Fidelity
is the squared overlap divided by the product of the two norms squared.
Mass error is the absolute deviation of integrated |ψ|² from one.
Compare the normalized spectral Hamiltonian expectation with analytic
energy. For the PDE use the RMS of iψₜ−Hψ with snapshots at t±1e−5.
The box uses an odd extension and separate endpoint checks. The diagnostic
shares a spatial operator with the Fourier solver. Analytic solutions and
finite differences provide separate checks. Values below use 256 intervals.

| Case and propagation | State RMSE | Mass error | 1 − fidelity | Energy MAE | PDE RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary, differences | 4.01e−6 | 1.48e−16 | ≈0 | 1.11e−16 | 1.00e−5 |
| Stationary, Fourier | 1.58e−16 | 4.07e−16 | ≈0 | 1.48e−16 | 2.20e−11 |
| Box, differences | 1.36e−5 | 1.04e−15 | 2.67e−10 | 2.59e−16 | 3.42e−5 |
| Box, Fourier | 2.32e−16 | 1.85e−16 | ≈0 | 3.70e−17 | 4.44e−11 |
| Oscillator, differences | 1.11e−4 | 3.70e−17 | 2.08e−7 | 4.42e−7 | 2.87e−4 |
| Oscillator, split Fourier | 2.62e−8 | 6.62e−14 | 1.24e−14 | 2.34e−14 | 1.95e−7 |
| Packet, differences | 2.44e−4 | 1.85e−15 | 9.43e−7 | 7.46e−15 | 6.09e−4 |
| Packet, Fourier | 7.42e−17 | 2.22e−16 | ≈0 | 7.40e−17 | 4.10e−11 |

Here ≈0 means within floating-point roundoff. The stationary difference
solution has unit fidelity and a measurable phase and residual error.
Keeping the oscillator grid at 128 and increasing symmetric splitting from
8 to 128 time steps reduced state RMSE from 2.686e−5 to 1.049e−7,
consistent with second order. This refinement leaves spatial truncation
and finite-domain assumptions in place.

### Predictability and late statistics

For 16 high-energy double pendula, the first sampled time at which the RMS
of the two wrapped angular errors exceeded .1 rad was measured every .05
through t=50. Relative to DOP853 at relative tolerance 5e−14, tightening
from 1e−12 changed the first-second angular RMS by 3.16e−13 and the
last-second RMS by .0207. One of these reference pairs crossed the
threshold, at 48.7. Late reference trajectories have limited precision.

| Perturbation or solver | Mean first crossing capped at 50 | Censored / 16 | Mean absolute first speed | Mean cos(q) |
| --- | ---: | ---: | ---: | ---: |
| DOP853 reference | — | — | 1.037 | .206 |
| First angle +1e−7 rad | 31.72 | 0 | .980 | .215 |
| RK4, one step per sample | 22.00 | 0 | 1.004 | .227 |
| RK4, two steps | 29.14 | 0 | .968 | .241 |
| RK4, four steps | 37.68 | 0 | 1.031 | .210 |
| RK4, eight steps | 43.41 | 3 | 1.032 | .201 |

The last two columns average within t=25–50 and then over starts. Each
perturbed case crossed between 25.5 and 39. A capped mean is a lower
bound on the uncensored sample mean. These samples cannot identify a
Lyapunov exponent or establish convergence of long-time statistics.

### Learning a field evolution map

[Twenty fits](results/v05/operators.json) predict one step Δt=.1. Each
method uses five seeds, the same 384 functions and 800 minibatch updates.
The [function splits](DATASET_CARDS.md) isolate calibration from fitting.
Each shifted view reuses the same 64 latent draws. Values below give
individual-model RMSE averaged over seeds, with sample SD for step 1,
on 64 grid points. Coverage counts whole functions lying inside the
ensemble's calibrated 90% simultaneous band at step 1. Step 16 is a free
rollout to t=1.6. The record includes step 4, paired differences, mass
error, relative L² error and interval widths.

| System | View | FNO step 1 | Covered | FNO step 16 | DeepONet step 1 | Covered | DeepONet step 16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| burgers | test | 0.0030 ± 0.0003 | 59/64 | 0.0208 | 0.0361 ± 0.0168 | 60/64 | 0.1362 |
| burgers | new_modes | 0.1438 ± 0.0069 | 0/64 | 0.0062 | 0.1541 ± 0.0021 | 33/64 | 0.1358 |
| burgers | interior_parameter | 0.0027 ± 0.0003 | 59/64 | 0.0235 | 0.0349 ± 0.0176 | 60/64 | 0.1350 |
| burgers | exterior_parameter | 0.0104 ± 0.0028 | 45/64 | 0.0275 | 0.0367 ± 0.0061 | 48/64 | 0.1326 |
| burgers | noisy | 0.0074 ± 0.0001 | 1/64 | 0.0215 | 0.0379 ± 0.0163 | 56/64 | 0.1371 |
| heat | test | 0.0029 ± 0.0004 | 61/64 | 0.0205 | 0.0334 ± 0.0183 | 60/64 | 0.1329 |
| heat | new_modes | 0.1431 ± 0.0038 | 0/64 | 0.0061 | 0.1549 ± 0.0021 | 25/64 | 0.1351 |
| heat | interior_parameter | 0.0027 ± 0.0004 | 59/64 | 0.0232 | 0.0319 ± 0.0192 | 62/64 | 0.1313 |
| heat | exterior_parameter | 0.0100 ± 0.0027 | 40/64 | 0.0268 | 0.0365 ± 0.0067 | 49/64 | 0.1375 |
| heat | noisy | 0.0073 ± 0.0001 | 0/64 | 0.0212 | 0.0354 ± 0.0177 | 58/64 | 0.1338 |

For the clean initial functions, increasing grid size 32 → 64 → 128
barely changed either learned model's one-step error. Finite differences
improved from .00149 to .0000944 for heat and from .00276 to .000178 for
Burgers. Spectral Burgers errors were 3.79e−4, 3.36e−7 and 9.48e−11.
The direct heat spectral result agreed to roundoff. Doubling the
Cole–Hopf reference grid from 256 to 512 changed any checked value by
at most 2.78e−15.

On modes 5–8, copying the input at step 1 (.1374 for heat, .1382 for
Burgers) beat both neural methods. Small late absolute errors for FNO on
these modes reflect rapid physical decay. The absolute errors alone give
little evidence of recovering the initial high-frequency dynamics.

Calibration uses rank 116 of 127 clean maximum standardized residuals for
each grid, horizon and method. Using multiplier 1.645 covered 27 clean
heat and 23 clean Burgers functions for FNO at step 1. Calibration raised
this to 61 and 59 with mean widths .0137 and .0150 respectively.
DeepONet's widths were .359 and .397. Both the noise and frequency tests
show why a clean calibration set gives no distribution-free protection on
shifted inputs. The simultaneous claim applies over space at one horizon.

### A physics-informed trajectory fit

A [five-seed comparison](results/v05/pinn.json) uses x=1+t²N(t), 64
points on [0,π] and the same initialization within each seed. Use data
MSE, equation residual MSE, or their sum. The L-BFGS limit of 300 iterations
allowed different numbers of objective evaluations. Closure calls ranged
from 39–78 for data, 126–376 for residual and 98–375 for both. The table
shows position RMSE at disjoint evaluation midpoints, mean ± seed SD.

| Objective | [0,π] | [π,2π] | [2π,4π] |
| --- | ---: | ---: | ---: |
| Data | .000196 ± .000137 | 1.291 ± .169 | 21.48 ± 2.51 |
| Residual | .0000332 ± .0000257 | .575 ± .105 | 10.57 ± 2.57 |
| Both | .0000128 ± .0000049 | .486 ± .120 | 7.81 ± 4.20 |

All three fit the training interval well. Even the best mean long-window
error exceeded the unit amplitude. A classical RK4 integration receiving
the true law at h=π/512 stayed below 8.1e−11 throughout these windows.
These continuous-time fits differ from the learned step maps.

### Relativistic and detector pilots

The [pilot protocol](PILOT_PROTOCOL.md) and [record](results/v05/pilots.json)
include the assumptions, all 12 orbit comparisons and all 256 synthetic
decay fits. No detector data were acquired.

* **Schwarzschild.** For r=p/(1+e cos χ), integrate u″+u=1/L²+3u² for
  u=1/r versus azimuth with L²=p²/(p−3−e²). Check the invariant
  E²=(1−2u)(1+L²u²)+L²(u′)² against ((p−2)²−4e²)/(p(p−3−e²)).
  Independent quadrature integrates √(p/(p−6−2e cos χ))−1 over one
  radial cycle. Maximum advance errors were 1.69e−7, 3.14e−10 and
  1.35e−13 rad at relative tolerances 1e−7, 1e−10 and 1e−13. At e=.6,
  p=8 the excess angle is 7.35582 rad versus the weak-field 6π/p=2.35619.
  At p=10,000 the values are .00188582 and .00188496. The approximation
  fails near the separatrix.
* **Decay timing.** Use an illustrative lifetime of 2.2 μs and a .2–8.2 μs
  acceptance gate. With 2,048 accepted events per replicate, the binned
  likelihood including 8% known accidentals gave bias +.00054 μs and
  RMSE .06865 μs. Ignoring the background gave .28230 μs RMSE, and the
  raw bin-center mean .14995 μs. Integrated bin probabilities agreed within
  4.0e−17. The nominal 95% profile intervals covered 243/256 replicates
  (Monte Carlo SE 1.37 percentage points) with mean width .278 μs.
* **Scintillator and PMT.** Fit a pulse with rise and decay scales 2 and
  12 ns, charge 4–12 pC and independent .08 pC readout noise per bin.
  Timing and charge RMSE were .088 ns and .348 pC on grid, .611 ns
  and .352 pC off grid, .944 ns and 1.094 pC with a second pulse at
  +14 ns and 60% charge. A calibrated residual test flagged 5, 40 and
  509 of 512 respectively. Even a single displaced pulse can trigger
  this test. It detects poor fit to the template without identifying
  the physical cause.
