# Transfer of a training-only auxiliary loss to other physical systems

## Registration T

The [harmonic pilot](results/jepa/harmonic/pilot/evaluation/analysis.json)
ran successfully and suggested small NRMSE changes accompanied by worse
winding at some doses. This is a bounded stress test of the same head,
with all four systems specified together before viewing harmonic
confirmation performance. There is no expansion of the deployed models.
No individual trained model should be assumed to generalize between laws.

Use [the original harmonic protocol](JEPA_PROTOCOL.md) for arms A–E,
stop and short sensitivities, normalized code loss, λ grid, pairing,
optimizer, 300 updates, train/validation separation, three pilot and
five separate confirmation seeds, locking and reporting. Each system
independently selects its B weight by minimum pilot scale state NRMSE.
Keep published pilot time prefixes for the approximate compute match.
The training and reference code, test data, settings and scoring are
frozen before T pilot training. Retain first scores and lock confirmation
settings before accessing confirmation performance. Zero-update transfer
from H is a separate secondary readout after locking both studies.

### Hypotheses and applicability

* T1. For the existing PR #6 force-fit hybrid, predicting a later
  representation of position may identify force deviations on a
  larger Duffing orbit. Compare with direct future-observation
  supervision at equal added model size.
* T2 and T3. For open systems, a loss tied to future codes may help
  distinguish genuine phase evolution from amplitude changes or a
  drive. Keep the original energy-exchange objective.
* T4. Future edge representations may help an attractive central model
  extrapolate to larger separations. Its symmetry and force sign are
  already supplied. Do not ascribe them to the auxiliary mechanism.

For each study the primary panel is larger scale. Compare B minus
A,C,D,E in mean state NRMSE at 300 updates and B minus A at approximate
matched CPU. Use the same interval gate as H. Also compare B minus A
in absolute unwrapped drift and circular chord MSE on each oscillator,
in true energy drift for closed systems, in mean absolute cumulative
work residual for open systems, and in both momentum drifts for the
isolated graph. Lower is better. These latter contrasts document
possible tradeoffs. No correction for multiple endpoints. Keep views
of each oscillator group together and stratify graph draws by the
two fixed α levels. Conditional means on resolved winding are
secondary. Any missing primary pairs prevent an improvement claim.

### Designs and controls

Clock h=0.1, 192 free steps, training segment length four. Use the
same amplitude ranges, four related views per group, counts and split
roles as H1 with new radii across T, H, the original PR #6 catalogues
and geometry. Exclude time-shift-equivalent spirals by their undamped
angle plus log-radius invariant, and driven orbits by the amplitude
after subtracting the periodic particular solution. Check complete
held paths against independent DOP853 and exact/elliptic trajectories.
Classical controls include RK4 with one and two substeps and a split
Verlet step. Check convergence and report residual floors.

| System | Observable loss preserved | Existing activation | Extra predictor context |
| --- | --- | --- | --- |
| T1 · unit-mass hardening Duffing | Squared force error at q, hybrid coercive potential, canonical Verlet | second tanh of bounded correction at q | p |
| T2 · damped | four-step residual and work balance, friction −0.2v | second tanh on q,v | none |
| T3 · driven | four-step residual and work balance, force 0.3 cos(2t) | second tanh on q,v,cos(2t),sin(2t) | none |
| T4 · four particles | squared planar force error, PR #6 positive central model with unequal masses | second tanh of existing edge embedding on squared separation divided by four and α | relative position dotted with relative velocity, squared relative speed, sum of inverse endpoint masses, edge weight |

T1–T3 use latent width 24. T4 uses width 19. Horizons are 1,2,4
for all clocks and 1,4,8 for edges. C predicts fixed codes of future
q for T1, q,v for T2 and T3, and the two edge inputs for T4.
B–E for T1 and T4 access future training samples beyond the force
labels received by A. C controls for that supervision. D passes no
auxiliary gradients. None of these context features require knowledge
of a future state, correct force or equation. Target encoding may use
the future clock phase in T3, which is also computable from the known
time and horizon.

Use the PR #6 algebraic free-graph law and mass-aware integrator,
h=0.04 and 80 steps. Set n=4, weighted paths, α=0.5 or 1 for train,
validation, ID and larger scale. Also assess n=6 paths, four-node
stars and α=1.5 paths in distinct panels. Same 320 training starts,
16 validation shapes and 16 pilot or 32 confirmation test shapes per
panel. All real edges of a graph are one sample cluster. Permute
whole target graphs for E. Use independent incidence-matrix forces
and refined adaptive references. Compare the known-law and half-step
controls, transformations, and the local Jacobian and reversal
diagnostics of the learned map. Exclude all earlier shapes even up to
uniform rescaling using normalized sorted squared distances.

A sampled SENTINEL v3 screen uses the existing physical laws.
For closed systems check sampled energy increments and cumulative
changes at 10⁻⁶ absolute tolerance, and for isolated graphs linear
and angular momentum at 10⁻⁹. For open systems supply trapezoidal
work over each interval and use an absolute tolerance 0.01. Report
the reference grid's own work residual. These dimensionless tolerances
describe supplied-grid checks only. Keep the continuous metrics.
No ordinary symplectic or autonomous reversal claim for a damped
or driven system. Instantaneous radius and winding on a nonlinear
or open orbit are polar diagnostics, not global action variables or
eigenfrequencies.

### Frozen probe transfer

After scoring T, take the H1 and H2 A and B **confirmation** encoders
and their linear probes fitted only on H training starts. Present the
same held-out ID and large-amplitude clock starts as T. For H2 set
the declared linear stiffness to 1. The encoders receive no system
label, damping, clock or force. Record direction, radius and true
mechanical energy readout errors, grouped by physical orbit, and
192-step state error without retraining. H2's frequency probe had
training targets √κ. A value at κ=1 cannot identify drive or nonlinear
frequency. Compare only the harmonic probe's exposed variables.
This secondary stress test identifies a missing context variable.
It supplies no evidence of inferring an unobserved system label.
