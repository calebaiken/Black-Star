# Extended numerical and operator comparisons

Retain all 15 [Dynamics benchmarks](BENCHMARKS.md). Extend the seven
trajectory checks with [independent adaptive references](AUDIT_V03.md)
and [six-system learning](GUIDANCE_PROTOCOL.md). The following prespecified
[configuration](configs/validation.json) covers the remaining fields, quantum
systems, chaotic sensitivity and two learned evolution operators.

* Compare historical finite differences and analytic fields at t=.4 with
  periodic Fourier propagation for heat, wave and 2-D heat, and a
  two-thirds-truncated pseudospectral Burgers solver with RK4. Measure error
  at grids 16, 32, 64, 128. Report time and spatial refinement separately
  when errors permit.
* Quantum units set ℏ=m=1. Compare the analytic family and finite differences
  with Fourier propagation, odd extension for the box and symmetric potential
  splitting for the harmonic potential. Use grids through 256. Report mass,
  normalized phase-independent fidelity, phase-sensitive error, energy
  expectation and an independent Schrödinger residual. The whole-line models
  use the finite interval [−10,10) with periodic numerical boundaries.
* For the double pendulum compare 16 starts (a,a/2,0,0), a from 2.4 through
  2.8, to a tightened adaptive trajectory. Record first angular RMS separation
  above .1 radians using wrapped differences, including censored cases, for
  a perturbation of 1e−7 radian and for numerical resolution changes.
  Report energy drift and descriptive statistics over the second half of
  50 time units separately. Long-term similarity of sample averages does
  not establish an invariant measure or trajectory accuracy.
* Learn one step for periodic heat and viscous Burgers from random zero-mean
  trigonometric inputs. Train 384 functions on modes 1–4, RMS .16–.36 and
  diffusivity .12, .18 or .24. Use independent validation, calibration and
  final sets. Pair the 64 new clean test functions with separate changes to
  modes 5–8, diffusivity .15 or .36 and additive Gaussian input noise of
  standard deviation .02. The target remains noiseless. These paired views
  share latent coefficients. Compare unseen **functions**, **parameters**,
  **resolutions** and **rollout horizons** separately.
* Compare the existing Fourier neural operator and a DeepONet with 32 fixed
  sensor readings plus the diffusivity, on the same batches and five seeds.
  Supply the diffusivity as a constant channel to the Fourier operator.
  Use the final step, 800 Adam updates, batch 32, and no evaluation-based
  model selection. Use 64 grid points for fitting and 32, 64 and 128 for
  testing. Compare copying the input, finite differences and Fourier methods.
  Use the heat semigroup and a finely resolved Cole–Hopf transform as
  references, verifying the change on doubling reference resolution.
* Estimate a 90% **simultaneous spatial band** separately at each horizon and
  resolution. Use the mean and sample standard deviation across five fits,
  with spread floored at .001. On 127 separate clean calibration functions,
  sort the maximum absolute error divided by spread. Use rank ceil(.9×128)
  with one-based indexing to inflate the bands. Report fraction of whole
  functions covered, width and the uncalibrated multiplier 1.645. Clean
  exchangeability is required for the split conformal interpretation.
  Coverage on noisy or shifted functions is empirical only.
