# Controlled dynamics and fields

Run `python -m blackstar benchmark all --output runs/physics-replica.json` from the
root. The [implementation](blackstar/benchmarks.py) generates its own float64
data. [Measurements](results/physics.json) include per-method elapsed seconds,
parameter counts, interpolation and extrapolation errors and diagnostics.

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
