# Constraint and geometry study · prespecified comparisons

Use [guidance.json](configs/guidance.json) for six dimensionless systems,
five paired seeds and fourteen 300-update fits per system and seed. The primary
outcome is free-rollout state RMSE through step 64 on new initial energy
levels or orbital scale. Report interpolation, one-step error and the longer
192-step outcome separately. Keep per-seed scores, means, sample deviations
and differences against the data-only step map. Also rerun the seven Dynamics
oscillator settings with all-step diagnostics and compare the overlapping
seeds with the original records.

## Data

Unit masses, canonical (q,v) order, step 0.1 and radians. Draw 32 fresh starts
per update. The oscillator training amplitude A is uniform on [0.5,1).
Use q=A cos θ with uniform θ and velocity chosen from the corresponding
conservative energy surface with sign −sin θ. Test 32 phases at A=.75 and
1.25. Potentials are q²/2, q²/2 + q⁴/4 for Duffing, and 1−cos q for the
pendulum. Linear damping adds −.2v. The driven oscillator adds .3 cos(2t)
with varied start time. Input to an unrestricted driven model includes sine
and cosine of twice the start time. Zero external work is inapplicable to
these two systems.

For planar Newtonian relative motion, GM=1 and potential −1/|q|. Train on
ellipses with semimajor axes 1–1.5, eccentricity 0–.15 and random rotations
and true anomalies. Compare interpolation (1.25,.1), larger orbits (1.75,.1)
and a distinct eccentricity shift (1.25,.32). Report true energy and angular
momentum drift. The primary comparisons use larger orbits. No collision or
relativistic model is intended.

Keep starts and minibatches paired across methods. Use the original exact
harmonic training transition and refined RK4 labels elsewhere. Check against
a separately implemented SciPy DOP853 reference at two tolerances. Compare
Euler, RK4 and split kick–drift–kick integration with the known equations.
Check for nonfinite outcomes. Preserve failed fits.

## Losses and information

The unrestricted predictor is a width-24 two-hidden-layer tanh residual map
with Adam at .005. Match its initialization across loss settings. Data loss
is mean squared one-step state error. Equation loss uses the implicit
midpoint defect. Balance loss compares true energy change with trapezoidal
work, including −.2v² or .3v cos(2t) when applicable. Both penalties can
have nonzero discretization error on exact continuous samples. Measure this
error directly. Use weight .2 per active term.

Compare data, equation, energy balance, both terms, both divided by
characteristic residual scales, adaptive weights from moving loss ratios,
weights from gradient-norm ratios and a one-sided gradient projection. Clip
adaptive ratios to [.05,20]. Only the projected condition removes auxiliary
gradient components opposing the data gradient. It preserves the data
gradient and uses fixed raw weights. This is a project-specific variant of
gradient projection.

Compare data-trained alternatives with different priors. Enforce inversion
symmetry on a residual map, use a neural ODE with RK4, learn an odd or central
position force with known kinematics, reuse the Hamiltonian network and the
restricted constant-diagonal-mass mechanical Lagrangian, and learn a
separable symplectic step. Supply the known external acceleration to the
structured mechanical models. Apply exact external subflows around the
learned kick–drift–kick map. Damped flow is conformally symplectic. Measure
learned Hamiltonian drift separately from true physical energy. Different
architectures have different parameter and derivative costs.

## Diagnostics and analysis

Record component losses, weights, gradient norms and all three pairwise
cosines **at every update**, before projection. Distinguish zero gradient
norms from agreement. Preserve raw histories under the run folder and publish
the cosine series plus summaries. For fixed-architecture auxiliary treatments,
relate early conflict frequency (first 100 updates) and whole-run frequency to
log extrapolation RMSE relative to the corresponding data baseline. Average
negative fractions over active auxiliary terms. Describe associations pooled,
within systems and under leave-one-system-out prediction against a constant
baseline. Report sample counts. Repeated seeds, shared training sets,
collinear objectives and method effects preclude a causal interpretation.

## Exploratory diagnostic after the first primary scores

The harmonic balance penalty reduced mean energy error slightly while the
mean trajectory error increased. Test whether phase errors account for this
observation, without changing weights or primary scores. Reuse the frozen
70 harmonic models. Roll out at initial radii .25, .5, .75, 1, 1.25, 1.5
and 2, at 32 uniformly spaced phases, with the original step and horizons.
Compare with the analytic, unit-frequency solution. Decompose state MSE
into radial and angular terms with a nonnegative identity, check their
sum against direct state error and report paired differences against
data-only fits. Include the exact rotation, the midpoint rotation of
angle 2 atan(h/2) and a stationary state as mechanical controls. All three
preserve energy. Only the first has the correct finite-time phase.
