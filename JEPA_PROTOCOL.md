# Does a latent prediction loss help Black Star?

## Registration 1 · harmonic motion

Base [PR #6](https://github.com/calebaiken/Black-Star/pull/6), commit
`7aefd982e76810c376974347f34254e2fd495bd7`.
The [raw recount](results/jepa/baseline/recount.json) motivates the questions.
All old panels serve as regression or exclusion records only. No publication,
software release or claim of autonomous discovery is implied.

### Decisions fixed before model development

H tests three existing backbones on fresh data. H1 asks whether a
phase-sensitive encoder improves long-horizon prediction when the supplied
energy balance already penalizes radial error. H2 asks the same question
with varied stiffness and a learned latent ODE. H3 is a structural negative
control for phase retention and a strong positive control for preserving
action. We expect the joint loss to lower rollout and phase errors for
H1 and H2. H3's learned input omits phase by construction. We expect
phase collapse in that hidden state even if its decoded trajectories excel.

Complete this pilot before introducing a mathematics experiment. Register
any transfer studies separately with new groups. No full training grid
in CI. Do not add loss terms in response to confirmation scores.

**Sequence.** Use only separate smoke data to exercise implementation.
Commit protocol, implementation, exact settings, generators, split and bank
commitments, reference checks, scoring and analysis before pilot fitting.
Freeze pilot and confirmation designs together. For each stage, fit all
models on development data, check the fit ledger and commit its lock
before evaluating. Publish first pilot outcomes. Use only pilot results
to freeze the selected setting and CPU prefixes in a separate commit
before confirmation fitting. Only then may locked confirmation models
be scored. Retain unsuccessful first results and record amendments.
Integrity and exclusion programs may process holdouts at generation,
but there is no holdout performance feedback into fitting or selection.
This is procedural separation. Public files and Git order cannot prove
blinding or the timing of private observations.

### Data and estimands

Use dimensionless time, h = 0.1, [Q,P] with phase arg(Q − iP),
I = (Q²+P²)/2 and H = √κ I. Four equally spaced views start at one
random angle at each radius. Keep all views, windows and quantities
for one radius in one group. Each view supplies one training segment
from its initial state. Exclude any reused radius, even at another κ,
across independent catalogues and the prior geometry and composition
catalogues. H2 and H3 intentionally share the variable-κ catalogue.
Freeze the 193-sample test arrays using PR #6 analytic rotations
checked by independently refined DOP853. Training and validation can
store shorter paths. Keep inference inputs separate from future labels.

| Section | κ | Radius | Groups per pilot / confirmation |
| --- | --- | --- | ---: |
| Train | fixed or development | 0.40–1.00 | 80 / 80 |
| Validation | fixed or development | 0.40–1.00 | 8 / 8 |
| ID | fixed or development | 0.40–1.00 | 16 / 32 |
| Scale | fixed or development | 1.60–2.10 | 16 / 32 |
| Frequency | held levels | 0.40–1.00 | 16 / 32 |
| Joint | held levels | 1.60–2.10 | 16 / 32 |

Fixed κ=1 for H1. H2 and H3 use development levels 0.64, 0.81,
1.21, 1.44 and held levels 1.69, 1.96, 2.25, 2.56 in equal counts.
Only H2 and H3 have the last two sections. These are new numerical
groups with a known form of shift. H2 also gets a zero-update control
on fresh nonharmonic systems in a separately registered transfer study.

| Study | Unchanged observable model and loss | Shared representation | Horizons in steps |
| --- | --- | --- | --- |
| H1 · harmonic | Geometry's balance transition, width 24. MSE on four free successors plus 0.2 times mean squared existing balance | second tanh on Q,P | 1,2,4 |
| H2 · flow | COSMOS LatentFlow, three inputs (Q,P,κ), latent 8, width 16. MSE on reconstructed start and eight successors including κ | existing encoder output | 1,4,8 |
| H3 · rate | PR #6 HarmonicRate multi, width 24. Existing phase loss on four successors | second tanh on I,κ | 1,4,16,32 |

H2 extends the existing two-coordinate example with one observed static
coordinate. The model learns its evolution too. Compute observable metrics
on Q,P only. Integrate the latent state once through the rollout, without
resetting it or forcing κ. Use the actual initial state at t=0 for drift
and accuracy, and record reconstruction and κ error separately. H3 uses
the original rotation and energy derivative. Its phase is supplied by a
skip path. The new auxiliary objective adds no physical equation.

### Experimental arms

Use a two-affine tanh predictor, hidden width 16, output the encoder width.
It sees the current embedding and horizon divided by maximum registered
horizon. Encode observations independently, with no future information in
features, normalization or inference. Target is detached. Auxiliary loss
is the mean squared Euclidean distance of L2-normalized vectors across
examples and horizons (epsilon 1e−8). For each arm keep the primary loss.
Compute it on the same labels and bank. Use identical initial backbone
weights within each seed. Initialize the auxiliary head in a separate RNG
stream shared across active arms. Remove the head for deployment.

| Arm | Treatment |
| --- | --- |
| A · base | Unmodified observable fit and no auxiliary parameters |
| B · joint | Add λ times auxiliary loss. EMA target, decay 0.99, initialized as a copy and updated after the optimizer |
| C · observable | Same predictor, loss scale, horizons and number of trainable parameters. Direct future-observation supervision in a fixed isometric code of [observation,1], no learned target. All rows of the code are active |
| D · detached | As B with detached context. Clip backbone and predictor separately in every active arm so gradient clipping cannot couple them. Require bitwise equality of final backbone and A |
| E · shuffled | As B with frozen derangements of whole target sequences within minibatch. No pairing to another view of the same group. Preserve the empirical target and horizon marginals |
| stop | As B using the current encoder without EMA and with detached targets |
| short | As B with the first horizon only. Keep its horizon input at the original scale |

For C use Q,P on the unit system, Q,P,κ on the variable system. Appending a
constant prevents normalization from deleting scale. This supplies a fixed
rescaled observation target, distinct from predicting a changing latent
target. H3 lacks phase inputs even for C. Evaluate persistence and an
independent known-law numerical or analytic control alongside A–E.
No variance or covariance regularization. Stop and short are prespecified
sensitivity analyses. Pilot adds two B weights. All pilot variants use
λ=0.01 except the light and heavy B arms (0.001 and 0.05).
For each backbone independently select the lowest mean B rollout NRMSE
on its pilot primary panel across the three weights. Break exact ties in
favor of the lower λ. Apply that same weight to all confirmation auxiliaries.
No checkpoint selection. Run confirmation even if every pilot B loses.

Use 3 pilot seeds, 5 new paired confirmation seeds, 300 updates, batch
16, AdamW defaults, constant rate 0.004, clip norm 1 and FP64, CPU
one thread, sequential fits. A full pass randomly permutes the 320 rows.
Track exposure and actual supervised coordinates, auxiliary target counts
and timings separately. Report process high-water RAM and check against
3 GiB. Last-step results are primary. For approximate compute matching,
use the minimum median pilot update CPU time across A–E, stop and short
within each system and the corresponding prefix of each fit, rounded to
the nearest whole update in [1,300]. Substitute selected B's observed
cost for B. Other pilot control costs use the central weight. Timers
include gradient instrumentation and target updates and exclude validation
and checkpoint serialization. Report actual CPU and update imbalance.
A shorter prefix sees fewer examples. Different training objectives can
have different exposures to labels. Compare inference without the head.

### Scoring and interpretation

Primary panels are scale for H1 and joint for H2 and H3. For each report
B minus A,C,D,E in 192-step state NRMSE at equal updates and B minus A
at the CPU prefixes. NRMSE divides RMS coordinate error by RMS reference
over noninitial times within a trajectory. Also register B minus A for
mean absolute final unwrapped phase drift in radians, circular chord MSE,
mean absolute true energy drift, and phase-probe chord MSE at equal
updates. For H2 and H3 add frequency-probe absolute error. For H3 also
compare direct rate error. Lower is better. Form seed-by-group arrays
by averaging views first. Incomplete winding prevents a favorable claim
on that endpoint. Retain invalid counts and the existing worst-chord
penalty for missing directions. Do not condition a positive result on
successful trajectories alone.

Report the signed mean paired difference, each seed, sample SD, and a
descriptive paired 95% percentile interval from 4,000 crossed bootstrap
draws. Independently resample seeds and underlying groups with replacement
within fixed κ strata. Use identical group draws across methods and
resampled seeds, keep time and views together. Show all comparisons.
These intervals condition on development data and levels. They have no
multiplicity correction. A seed count of five limits resolution.

For this study alone call a result a **predictive benefit beyond controls**
only if the four equal-update NRMSE intervals and B−A CPU interval are
strictly below zero. Call phase improved only if both phase intervals
are below zero with full coverage. Report energy separately. A lack of
evidence of deterioration cannot prove equivalence. Require the benefit
gate plus no observed mean energy worsening to recommend routine use on
a given harmonic task. No cross-task pooling or claim of law discovery.

Secondary measurements include one-step error, frequency from winding,
radial error, maximum excursions, action, applicable learned energy and
structural checks, every panel, prefix, rate and horizon ablation. Measure
variance, covariance, correlation redundancy, entropy effective rank,
dominant eigenvalue fraction, within-orbit phase variation, normalized
target error and persistence at each horizon, and physical-parameter
sensitivity by central differences. Estimate unweighted objective gradient
norms and cosine on the shared encoder before clipping at the first and
every tenth update. A missing or zero gradient has no cosine. Preserve
the trace. Compare raw and λ-scaled norms. Do not infer causal mediation
from correlations.

Fit affine ridge probes on frozen training embeddings only, with intercept,
centered scale from training and ridge 0.001 on the mean squared loss.
Predict unit phase direction, radius, action, physical energy, κ and √κ.
Record direction chord and quadrant accuracy, scalar absolute errors and
training-relative baseline errors. Exclude constant frequency and κ
probes on H1. Flag global collapse at centered mean feature variance
≤1e−10 and phase loss at within-orbit variance fraction ≤1e−8 or global
collapse. Examine covariance of both raw and normalized codes. A flat
target or a successful probe cannot establish the quality of the decoded
trajectory. Distinguish this diagnostic from training supervision.

### H supplementary checks fixed before the first pilot fit

Use the existing SENTINEL v3 sampled balance test per decoded trajectory
with the true harmonic energy, declared conservative environment and
absolute tolerance 10⁻⁶ (dimensionless energy units). Also score state
NRMSE through times 0.8, 3.2 and 9.6 when the grid supports them.
These checks are secondary. A stationary path is an intentional example
of exact energy balance and incorrect phase. A successful sampled check
addresses only the declared balance. Never route a verdict into a fit,
model choice or decoder. The primary endpoints above are unchanged.

### Overhead and latent skill

Report per-seed optimizer CPU ratios to the corresponding A, time per
presentation, deployed versus trainable parameters and actual CPU-prefix
imbalance. Also report the mean of the paired log CPU ratios exponentiated
and its paired seed-only percentile interval using the study bootstrap
draw count and seed. Treat timing as system-specific. The measured costs
include the registered diagnostics.

On each primary panel compare B to D within seed at the maximum trained
horizon. Define latent skill as one minus mean squared chord error divided
by the mean persistence error. Persistence uses the target encoder at
the current state. Omit skill when the persistence denominator is ≤10⁻¹⁰.
Show how often better skill accompanies a better decoded trajectory.
Report even when both skills are negative. Different encoders, scaling
and predictor difficulty preclude treating this diagnostic as a controlled
causal effect or pooling a correlation across systems.
