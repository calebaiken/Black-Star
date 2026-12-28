# Can a latent forecast improve Black Star's predictions?

**Keep the auxiliary head off by default.** Across seven physical settings
and two mathematical settings, none met the registered requirement for
improvement over all controls. In the fixed harmonic test it **increased**
mean absolute phase drift by 0.352 radians. In the COSMOS latent flow the
mean change in normalized trajectory error was −0.00032 with a paired
interval spanning both signs. The mathematical reader repeated the same
mistake on every withheld composition with or without the auxiliary task.
Ten joint examples changed that outcome in both arms.

The training cost was material, from **1.19× to 1.85×** the original
update CPU time for physics and **2.59× to 2.79×** for trees. The
trained predictor and target can be removed entirely for deployment.
The evidence concerns these small models, losses and shifts. It gives
no estimate of the value of predictive pretraining in general.

A [post-hoc test of the frozen encoders](JEPA_PHASE_AUDIT.md) helps
interpret the phase result. Every fixed-harmonic encoder retained enough
information to recover the initial phase. The trained readout and
transition still performed worse on average with the auxiliary loss.

[80 comparisons with individual seeds](results/jepa/CONFIRMATION.md) ·
[Evidence index](results/jepa/README.md) ·
[Equations and implementation](JEPA_ARCHITECTURE.md) ·
[CPU reproduction](JEPA_REPRODUCTION.md)

![Paired differences in normalized trajectory error, CPU cost and composition results](results/jepa/figures/paired.svg)

## What carried over from PR #6

The [live branch inspection](results/jepa/baseline/inspection.json)
placed [PR #6](https://github.com/calebaiken/Black-Star/pull/6) at
`7aefd982e76810c376974347f34254e2fd495bd7`. All six proposals formed an
open stack. The branch `research/jepa-auxiliary` starts at that tip.
The package remains 0.5.0. The inherited suite passed 823 tests before
implementation. The base had 370 files under `configs/` and `results/`.

The [recount from original predictions](results/jepa/baseline/recount.json)
and a [fresh run of PR #6](results/jepa/baseline/strict_replay.json)
agreed. On that stack, 408 fits took 139,200 updates. All 1,061 checkpoint
weight digests and aggregate prediction digests matched, with 102 fits
restarted deliberately. Only 635 checkpoint files matched byte for byte.
The replay checks numerical repeatability in the same software environment.
The recount checks the reported quantities with alternative calculations.
Neither constitutes external replication.

| Prior observation | Recount | Question carried forward |
| --- | --- | --- |
| Unmarked tree reader | 240/240 correct operand fields and products, 240/240 missed shifts | Can a training-only target help recognize the joint rule? |
| Fresh power-location comparison | 0% global, 90% with a marked node or the supplied subtree | Can we improve the unmarked reader without giving it that node? |
| Large Duffing orbits | 4.7773 bounded, 0.5298 hybrid, 0.02745 with the correct two-coefficient basis | Does a predictive target help a model that already has a coercive backbone? |
| Harmonic energy learner | 5.811 rad absolute phase drift | Can an apparently invariant representation lose essential motion? |
| Proof ordering | Learned, compact and inner-first all solved 48/60 | Keep verification downstream. No evidence here warrants changing search. |

The old groups were excluded from the new primary evaluation. The
letter A below means the corresponding inherited model and observable
objective fitted on **new** data. H2 adapts the existing LatentFlow input
to include observed stiffness. Historical numbers above are a baseline
audit, never the denominator of a new paired effect.

## How the comparisons were protected

[Harmonic](JEPA_PROTOCOL.md), [other physics](JEPA_TRANSFER_PROTOCOL.md)
and [trees](JEPA_COMPOSITION_PROTOCOL.md) have separate registrations.
H ran first. T was specified after the H pilot and before H confirmation
scores. X started after the working dynamics experiment. Within each
study the designs, generators and scoring code preceded pilot fits.
Model locks preceded scoring. The pilot selected an auxiliary weight
and CPU checkpoint steps before confirmation. The
[commit index](PROJECT_STATE.json) and [history check](examples/audit_jepa_commits.py)
make this order auditable. Repository history cannot prove that an
operator was blind. The published cases are now regression fixtures.

* Each study used three pilot seeds and five separate paired confirmation
  seeds. H used 1001–1003 and 1011–1015, T used 1101–1103 and 1111–1115,
  X used 1201–1203 and 1211–1215. No pilot scores enter confirmation means.
* Identical initial backbones, ordered minibatches, primary labels and
  optimizer schedules were required within a comparison. Each fit used
  300 AdamW steps, batch 16, constant learning rate 0.004 in physics
  (FP64) or 0.002 for trees (FP32). This gives 15 passes over 320 states
  or 10 over 480 prompts. Confirmation uses the last weights and a
  separate, fixed earlier CPU comparison. No validation-best selection.
* Physical confirmation uses 32 new groups per panel. A clock group has
  four related views. One particle graph includes all its edges. No time
  point or view is another independent sample. H2 and H3 share groups.
  In X, both training conditions see the same 96 test prompts per panel.
  There are just four effective structures in each.
* The [independent exclusion audit](results/jepa/groups.json) counts
  688 new harmonic radii, 876 other radii and 968 graph shapes across
  smoke, development and test. It compares squared-distance ratios for
  graphs, accounts for the clock symmetries and checks 1,738 new
  mathematical sources and their two transforms. Ten exact evaluations
  distinguish these degree-bounded polynomials. The 5,214 polynomials
  are distinct from one another and from the prior comparable set.
  These screens address specified overlaps. Nearby values, common
  subexpressions and a shared physical law remain possible.
* Differences subtract the named control from B. Average views within
  groups, then use the same draws for the paired arms. The descriptive
  95% intervals resample seeds and underlying groups independently
  4,000 times, preserving fixed stiffness, graph exponent or template
  strata. They condition on the training data and these levels, use five
  seeds and have no multiplicity correction. Larger claims need fresh
  groups. Zero-width intervals at a floor or ceiling have limited power.

### Treatment and controls

The implemented [head](blackstar/jepa/auxiliary.py) predicts a detached,
unit-normalized target from an existing hidden state, lag and any known
context. The two affine layers have 16 hidden units. Squared chord loss
adds to the unchanged observable loss with weight λ. The EMA coefficient
is 0.99. Targets update **after** the optimizer. Each physical context is
a single Markov observation. An input tree contains no target tree or
operation location. All future information belongs to training targets
or subsequent grading.

| Code | Intervention | Why it matters |
| --- | --- | --- |
| A | Original model, disabled by default | Reference fit, no auxiliary head |
| B | Shared encoder with EMA target | Tests the joint gradient |
| C | Same head predicting a fixed observation code | Same trainable size and horizons, different supervision |
| D | B with detached context | The head can learn while the encoder follows A |
| E | Derange whole target sequences within a minibatch | Preserve marginals while disrupting alignment |
| Stop | Current, detached encoder as target | Removes EMA lag |
| Short | First target only | Limits how far ahead the predictor trains |

Every A/D final backbone digest agreed across all **72** system–seed
pairs, including pilots. Separate gradient clipping matters for this
test. C predicts fixed future coordinates for dynamics or transformed
node and edge counts for trees. T1 and T4 give auxiliary models extra
future training observations beyond A's force labels. The control is
parameter-matched, while representation geometry, teacher cost and
information content can differ. No model sees a true force or a future
reference as an inference feature. The classical and exact controls
deliberately receive supplied operations.

### Selection on pilots

These are pilot means on their own primary panels. Lower NRMSE wins
for H and T, higher joint recognition for X. Ties go to smaller λ.
Full-precision choices are in the [H](results/jepa/harmonic/selection.json),
[T](results/jepa/transfer/selection.json) and [X](results/jepa/trees/selection.json)
records.

| Setting | A | λ .001 | λ .01 | λ .05 | Selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| H1 · fixed harmonic | 1.545 | 1.544 | 1.537 | 1.525 | .05 |
| H2 · latent flow | 1.109 | 1.1088 | 1.1021 | 1.0965 | .05 |
| H3 · action and rate | 1.453 | 1.452859 | 1.452897 | 1.452981 | .001 |
| T1 · Duffing | .4755 | .4768 | .5567 | .6708 | .001 |
| T2 · damped | .8236 | .8228 | .8130 | .8593 | .01 |
| T3 · driven | 1.316 | 1.3155 | 1.3224 | 1.3585 | .001 |
| T4 · particles | .3439 | .3437 | .3432 | .3411 | .05 |
| X1 · withheld | 0 | 0 | 0 | 0 | .001 |
| X2 · ten joint examples | 1 | 1 | 1 | 1 | .001 |

The favorable H1 pilot direction reversed in confirmation. T1 showed a
pilot cost to increasing λ. No weight was retuned on confirmation.

## Confirmation at fixed exposure

Each number is a mean of five seeds. The physical outcome is whole-path
state NRMSE, lower is better. Compute the RMS error over coordinates
and noninitial times for each trajectory, divide by that reference's
RMS state, then average. Clocks run 192 steps of 0.1. Graphs run 80
steps of 0.04. All variables are dimensionless. X reports the fraction
of complete readings, higher is better.

| Panel | A | B | C | D | E | Stop | Short |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 · scale | 1.4666 | 1.4863 | 1.4636 | 1.4666 | 1.4138 | 1.475 | 1.482 |
| H2 · scale and stiffness | 1.1135 | 1.1131 | 1.1005 | 1.1135 | 1.1182 | 1.119 | 1.111 |
| H3 · scale and stiffness | 1.4324 | 1.4324 | 1.4324 | 1.4324 | 1.4324 | 1.432 | 1.432 |
| T1 · scale | .4458 | .4452 | .4459 | .4458 | .4452 | .4457 | .4450 |
| T2 · scale | .6250 | .6401 | .6158 | .6250 | .5870 | .6489 | .6430 |
| T3 · scale | 1.448 | 1.449 | 1.450 | 1.448 | 1.448 | 1.449 | 1.449 |
| T4 · scale | .2896 | .2872 | .2883 | .2896 | .2917 | .2912 | .2874 |
| X1 · combo | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| X2 · combo | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

**No setting passed the full test.** This required strictly favorable
intervals against A, C, D and E at 300 updates, plus against A at
the pilot-derived CPU prefixes. Only two of the 80 registered
confirmation contrasts favored B by this rule individually. Both
concern H3, a model whose hidden input cannot carry phase. Its
full-budget difference against E was −0.0000234 and its comparison
with A at the shorter prefix was −0.00730. The latter conflates
training duration and objective. Neither identifies a phase benefit.

| Panel | B − A at 300 | Paired 95% interval | B − A at CPU prefix | Paired 95% interval |
| --- | ---: | --- | ---: | --- |
| H1 | +.01962 | [.00187, .03821] | +.01463 | [−.01090, .03996] |
| H2 | −.00032 | [−.02064, .01889] | −.00529 | [−.04583, .02320] |
| H3 | +.000041 | [−.000039, .000176] | −.00730 | [−.01501, −.00122] |
| T1 | −.00061 | [−.00367, .00226] | +.4213 | [.3813, .4552] |
| T2 | +.01509 | [−.00172, .03079] | +.05974 | [.00912, .1086] |
| T3 | +.00103 | [−.00176, .00404] | −.00434 | [−.03724, .03268] |
| T4 | −.00238 | [−.00978, .00343] | −.00337 | [−.01995, .01060] |
| X1 | 0 | [0, 0] | 0 | [0, 0] |
| X2 | 0 | [0, 0] | 0 | [0, 0] |

E is an important counterexample. On H1, B's error exceeded E's by
0.07251 [0.02872, 0.11567]. On T2 the gap was 0.05313 [0.03443,
0.07460]. Breaking correspondence can change the optimization in ways
that help. These comparisons do not show that shuffling is a reliable
training strategy. Selecting E from these holdouts would use test
outcomes for model selection.

## Harmonic motion and the representation question

![Example free paths and PCA projections of observed states for harmonic models](results/jepa/figures/harmonic.svg)

The plots show fixed examples. The axes of each latent projection
are fitted separately. Orientation, color and apparent geometry do
not define a common coordinate system. See the
[per-seed measures](results/jepa/harmonic/confirm/evaluation/per_seed.csv)
for all 32 groups, alternate panels and controls.

The probes are affine ridge regressions fitted **only to training
activations**. Phase error is squared chord distance between predicted
and true unit directions, assigning 4 to unresolved directions.
Energy, action, radius, frequency and stiffness use absolute error.
An arrow shows A → B. These are observations at the initial state,
separate from the subsequent forecast.

| Primary panel readout | H1 | H2 | H3 |
| --- | ---: | ---: | ---: |
| Phase chord | .335 → 1.086 | .00401 → .00424 | 4 → 4 |
| Correct quadrant | 78.9% → 57.7% | 95.2% → 94.4% | 0% → 0% |
| Energy | .598 → .501 | 1.942 → 1.979 | .559 → .562 |
| Action | .598 → .501 | 1.244 → 1.282 | .240 → .241 |
| Amplitude | .137 → .137 | .794 → .847 | .663 → .664 |
| Frequency | fixed | .0965 → .0939 | .0594 → .0592 |
| Stiffness | fixed | .374 → .369 | .161 → .161 |
| Encoder sensitivity to κ | fixed | .799 → .794 | .676 → .677 |

**H1 lost phase readability.** The interval for B−A phase probe
error was [0.271, 1.116]. Energy became easier to decode linearly on
average. The original balance penalty remained in place, yet the
observable absolute energy drift moved from 0.261 to 0.280. Absolute
unwrapped phase error rose from 3.925 to 4.277 rad, a difference of
+0.352 [0.230, 0.548]. Circular error rose from 2.387 to 2.431 with
an interval on the change spanning zero. Loss of linear readability
alone cannot establish that the nonlinear code lacks the information.
The [inverse check below](#what-the-encoders-retain) directly tests this.

**H2 retained useful start directions while losing trajectory fidelity.**
The frequency probe error change was −0.00264 [−0.01173, 0.00684].
B's reconstructed starting coordinates had RMSE 0.595 and its decoded
stiffness MAE was 1.070 during rollout. The model receives κ at the
start, evolves its latent state without resets and must reconstruct κ
itself. Circular error moved from 2.024 to 1.982. Of 640 trajectories
per arm, 20 in A and 14 in B failed the winding screen. A radius at
or below 10⁻⁶ or a step of at least π/2 in magnitude prevents reliable
unwrapping under the protocol. **29 of 160 paired seed–groups were
incomplete.** The conditional means of 18.47 and 20.87 radians have
different coverage. We report no paired winding estimate for H2.
With the amplitude in range and only κ held out, NRMSE rose from
1.355 to 1.530. With only amplitude held out it was 1.034 → 1.035.

**H3 is phase-blind by construction.** The encoder takes action and
stiffness. Its input is identical across phase views in exact arithmetic.
A separate rotation path carries the known starting direction. The raw
within-orbit variance fraction was 3.6×10⁻³¹ for B, despite nonzero
overall variance. The phase probe resolved zero directions. Copying
the target code at time zero was effectively perfect at all horizons.
An information-free forecast of a constant can score well.

H3's B fit had true energy drift 1.05×10⁻¹⁴, learned energy drift
5.74×10⁻¹⁵ and local symplectic defect 6.49×10⁻¹⁷. Its mean rate
was 0.507 against a mean true rate of 1.45. The 0.943 rate error over
19.2 time units accounts for approximately **18.11 radians** of drift.
This is a direct counterexample to using conservation as a proxy for
phase. An even simpler stationary path passes sampled energy checks
while yielding NRMSE 1.40–1.42. The supplied analytic rotations reach
NRMSE below 7×10⁻¹⁵. The refined time-step controls score 0.00118
on H1 and 0.00362 on H2/H3.

## Does the finding extend beyond harmonic motion?

![Duffing, damped, driven and particle examples, with probe and trajectory diagnostics](results/jepa/figures/transfer.svg)

These are new fits for each law. [T confirmation](results/jepa/transfer/confirm/evaluation/means.csv)
includes the full panels, alternate training budgets and controls. All
clock frequency errors below come from winding over the sampled window.
For open and nonlinear systems this measures rotation in the displayed
plane. It is not a claim about a global action coordinate.

| Test | ID NRMSE A → B | One-step NRMSE A → B on primary | Full RMSE A → B on primary | Radius MAE A → B | Frequency error A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| H1 | .314 → .342 | .0237 → .0257 | 1.911 → 1.935 | .150 → .161 | .204 → .223 |
| H2 | 1.284 → 1.341 | .437 → .444 | 1.486 → 1.485 | 1.002 → .974 | .962 → 1.087 conditional |
| H3 | .590 → .590 | .0942 → .0942 | 1.909 → 1.909 | <10⁻¹³ in both | .943 → .943 |
| T1 | .0482 → .0475 | .0109 → .0109 | .858 → .857 | .274 → .274 | .0388 → .0388 |
| T2 | .320 → .331 | .0233 → .0239 | .422 → .432 | .0463 → .0449 | .0252 → .0256 |
| T3 | .304 → .304 | .0205 → .0205 | 1.911 → 1.912 | .155 → .154 | .192 → .193 |
| T4 | .0409 → .0401 | .0139 → .0138 | .204 → .202 | — | — |

**T1 · hardening Duffing.** The coercive hybrid learns force using the
original positive polynomial backbone and bounded neural correction.
Its large-orbit B NRMSE went from .0309 through step 8 to .0781 through
32, .2277 through 96 and .4452 overall. Absolute phase drift was
.746 → .745 rad. Mean absolute true energy drift was .1067 → .1066,
learned energy drift .01773 → .01774. The supplied kick–drift–kick
map's B symplectic defect was 3.47×10⁻¹⁷. No B path crossed the recorded
bound. Finite paths do not establish confinement. See the
[conditions on the potential](COMPOSITION_ARCHITECTURE.md).
The prefix penalty was large. At 155 updates B scored .8671 against
.4458 for A at 300. The time ratio was .928, so the nominal match
also left B with less actual optimizer time.

**T2 and T3 · work exchanges.** The original transition loss includes
work by friction or the prescribed drive. The cumulative residual is
the change in true mechanical energy from the start minus the signed
work, using trapezoidal quadrature at each step. We
average its magnitude over time. The curves change energy physically.
We do not impose autonomous reversal or a conservative map on these fits.

| Open system | Absolute drift in rad A → B | Circular MSE A → B | Work error A → B | Work change interval | Reference work floor |
| --- | ---: | ---: | ---: | --- | ---: |
| Damped | .484 → .492 | .551 → .577 | .1068 → .1093 | [−.01039, .01505] | .000397 |
| Driven | 3.691 → 3.697 | 2.229 → 2.230 | .1999 → .1968 | [−.00994, .00294] | .000597 |

**T4 · interaction graph.** On six-particle paths NRMSE moved from
.0449 to .0442, on stars from .0504 to .0497 and at extrapolated
exponent α=1.5 from .1224 to .1209. These are descriptive shifts
within the supplied family. Sensitivity of the edge code to α rose
from .754 to 1.410. Sensitivity alone cannot identify the correct force.

The B model's combined normalized force equivariance defect was
2.15×10⁻¹⁶. Linear and angular momentum drifts were 7.02×10⁻¹⁶ and
4.22×10⁻¹⁶. This is expected from the inherited pair symmetry and
central force. The sampled SENTINEL momentum checks passed on all
primary A and B paths. True energy drift remained .343 → .340.
A position-dependent central message can depend on neighboring edges.
Local reversal error of 3.68×10⁻¹⁸ in B coexisted with a symplectic
defect of 7.72×10⁻⁵. A potential gradient is not guaranteed here.

**What the physical checks establish.** On their primary panels both
A and B passed the sampled energy check throughout H3. Neither passed
on H1, H2 or T1–T4 at the stated tolerances. This includes the
work-corrected test on T2 and T3. A 10⁻⁶ absolute energy threshold in
a discrete simulation can fail even with the supplied force law.
The separate trajectory and balance errors are essential. A successful
check applies only to that sampled law and tolerance. No verdict updates
the model.

### Numerical resolution

The [harmonic design](results/jepa/harmonic/design/index.json) and
[transfer design](results/jepa/transfer/design/index.json) record
the original numerical checks per section. Analytic harmonic motion
and refined DOP853 differed by at most 8.0×10⁻¹² on H confirmation.
On the T scale panels the analytic or elliptic discrepancies were
4.11×10⁻¹¹ or smaller. Graph force implementations agreed within
4.45×10⁻¹⁶ on the scale panel. Tightening the adaptive tolerances by
100 changed the graph reference there by at most 3.92×10⁻⁹.
These comparisons check numerical consistency under known equations.

| Supplied-law method | Duffing | Damped | Driven | Particles |
| --- | ---: | ---: | ---: | ---: |
| Single RK4 step per interval | .00196 | 5.19×10⁻⁶ | 9.24×10⁻⁶ | — |
| Two RK4 substeps | .0000889 | 3.23×10⁻⁷ | 5.78×10⁻⁷ | — |
| Split or Verlet step | .0611 | .00285 | .00470 | .000248 |
| Two particle substeps | — | — | — | .0000620 |

Numbers are full primary-panel NRMSEs. For these questions a classical
solver with the correct law is a far stronger prediction control.

### Transferring a frozen harmonic model without updates

The [secondary test](results/jepa/transfer/zero_update.json) used
15,360 paths, including repeated conditions, across the ID and scale
panels. Reuse the H training probes without refitting. H2 receives
κ=1. Neither model sees a law label, drive clock or damping estimate.
The initial state cannot uniquely determine the future across laws.

| Frozen fit | Duffing scale A → B | Damped scale A → B | Driven scale A → B |
| --- | ---: | ---: | ---: |
| H1 state NRMSE | 1.344 → 1.353 | 1.929 → 1.979 | 1.462 → 1.480 |
| H1 probe chord | 1.528 → 2.442 | .3415 → 1.186 | .3418 → 1.166 |
| H2 state NRMSE | 1.081 → 1.075 | 1.191 → 1.212 | 1.047 → 1.066 |
| H2 probe chord | .00544 → .00613 | .00253 → .00260 | .00235 → .00260 |

Across these six large-scale comparisons no state-error interval
favored the joint method. H1's direction probe deteriorated on each.
H2 could read the present direction while making poor forecasts under
changed laws. This experiment tests robustness to missing context.

## What the auxiliary task learned

At fixed target weights the normalized loss compares directions.
A repeated embedding can be a competitive prediction when the requested
lag is short. The table gives mean B squared chord errors in horizon
order. The persistence column uses the same target encoder on the initial
state. D learns a predictor using the unchanged A backbone. Skill is
one minus the ratio of mean errors, computed **within each seed** at the
last target and then averaged. A positive value beats persistence.
X denotes the two training transformations D(F) and vF.

| Setting | Lags or transformations | B errors | Persistence errors | B skill | D skill |
| --- | --- | --- | --- | ---: | ---: |
| H1 | 1, 2, 4 | .0448, .0324, .0562 | .00906, .0360, .1411 | .601 | .615 |
| H2 | 1, 4, 8 | .0582, .0293, .3269 | .0142, .2175, .7850 | .584 | .588 |
| H3 | 1, 4, 16, 32 | .0916, .0914, .0909, .0906 | all <10⁻³⁰ | undefined | undefined |
| T1 | 1, 2, 4 | .0299, .0289, .0468 | .00577, .0222, .0779 | .391 | .377 |
| T2 | 1, 2, 4 | .0495, .0363, .0600 | .00944, .0375, .1471 | .592 | .597 |
| T3 | 1, 2, 4 | .0431, .0262, .0588 | .0117, .0465, .1820 | .677 | .675 |
| T4 | 1, 4, 8 | .0702, .0691, .0638 | .000013, .000369, .00310 | −25.0 | −23.1 |
| X1 | D, M | .291, .138 | .0782, .251 | .104 | .113 |
| X2 | D, M | .177, .0938 | .0843, .217 | .403 | .400 |

All six oscillator heads lost to persistence at the first lag. At the
last one, five beat it, while the invariant H3 target had a denominator
below 10⁻¹⁰. Better auxiliary prediction did not reliably accompany better
rollouts. In T3, B improved on D's skill on four seeds. Only one of
those four improved state error. On T4 even the longer horizon was
harder than simply copying a slowly changing edge code. See the
[seed comparisons](results/jepa/overview/latent_skill.csv).
The two models can have different target geometry. The comparison
cannot isolate a causal effect of changing representation quality.

### Variance and competing gradients

No B context on the primary panels met the global variance-collapse
threshold. Only H3 among the harmonic fits was phase-blind under the
within-group test. The [raw and unit-vector profiles](results/jepa/README.md)
also contain channel variances, spectra and off-diagonal covariance.
Effective rank is the exponential entropy of normalized covariance
eigenvalues. The two X reads see only four structures in this panel,
which itself limits rank.

| Setting | Raw variance B | Effective rank A → B | RMS off-diagonal correlation B | Mean cosine | Negative cosine | λ-scaled gradient ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 | .233 | 2.13 → 2.15 | .678 | .102 | 34.8% | .757 |
| H2 | .399 | 2.19 → 2.17 | .647 | .249 | 25.8% | .111 |
| H3 | .00277 | 1.43 → 1.44 | .773 | .121 | 39.4% | .000946 |
| T1 | .0280 | 1.71 → 1.70 | .734 | .016 | 47.7% | .00266 |
| T2 | .229 | 2.13 → 2.15 | .682 | .244 | 23.9% | .255 |
| T3 | .217 | 2.45 → 2.49 | .650 | .111 | 34.8% | .0387 |
| T4 | .0341 | 1.51 → 1.68 | .736 | .055 | 40.6% | 1.81 |
| X1 | .0497 | 1.12 → 1.12 | .791 | −.007 | 58.7% | .00897 |
| X2 | .0235 | 1.12 → 1.12 | .804 | .015 | 45.8% | .0108 |

[Gradient records](results/jepa/overview/gradient_trace.csv) sample
the shared encoder before clipping at update 1 and every tenth update.
The ratio averages the five within-seed medians of
λ‖∇L_aux‖/‖∇L_base‖. A missing or zero gradient has no cosine.
The same nominal weight can exert very different pressure. T4 had
large auxiliary gradients and little trajectory change. H1 worsened
despite a positive mean cosine. These diagnostics do not establish
that gradient conflict caused a given outcome. With no observed
global collapse and an explicit invariant input in H3, we did not
add a variance penalty or change the loss after scoring.

## Mathematical transfer after the dynamics pilot

The reader learned to copy typed numeric roles and predict two choices,
an inner shift and an outer product. AXIOM supplies the unmarked tree.
Neither a selected power nor future structures enter the context.
Differentiation and multiplication by the variable supply the two
**target** trees in training. After decoding, an exact renderer uses
the predicted roles and switches. Success requires a SENTINEL v3
verification and an exact coefficient match. A separate
[forward-mode check](examples/regrade_jepa_trees.py) regraded the
outputs. The [X registration](JEPA_COMPOSITION_PROTOCOL.md) gives
the grammar, derivative formula and provenance.

| At 300 updates, A and B separately | X1 · combination withheld | X2 · ten examples |
| --- | ---: | ---: |
| All operand fields | 480/480 | 480/480 |
| Product switch | 432/480 | 480/480 |
| Inner shift | 0/480 | 480/480 |
| Complete reading | 0/480 | 480/480 |
| Verified derivative | 0/480 | 480/480 |
| Contradicted by SENTINEL | 480/480 | 0/480 |
| Abstention, decode failure or unresolved | 0 | 0 |
| Seen panel complete reading | 100% | 100% |
| Novel panel complete reading | 50% | 100% |

Both comparisons use the same **96 prompts × five seeds**, not 480
independent structures. The deterministic structural control verified
all 96 primary prompts. X2 changes 20 out of 480 training expressions,
introducing ten 11 cases and ten compensating 00 cases. Both switch
marginals, total supervised tokens and input order indices were
preserved. All new 11 training examples came from one other form.
There were four primary masked source trees and **one** anonymized
derivative shape. Whole-template resampling retained the 1.0 difference
between X2 and X1 for A and B on these four forms. The
[template comparison](results/jepa/trees/confirm_templates.json) is a
paired training-distribution intervention, not an independent replication.

The shuffled control always changed the source template and the vF
shape. The anonymous D(F) shape still matched on 8,338 of 24,000
presentations in X1 and 7,834 in X2. This limits what shuffling can
test. Floor and ceiling outcomes left no measured gap between A and B.
The successful readings show the value of particular training coverage
with supplied parsing, arithmetic and rendering. They establish no
general differentiation procedure or proof discovery.

## Resource use and deployment

CPU times are measured on the original Linux run with one PyTorch
thread, sequential fits and training diagnostics enabled. The table
shows the mean optimizer time in seconds at 300 steps. Ratios are
geometric means of **paired** times, so they can differ from a ratio
of means. EMA parameters are frozen copies. The A checkpoint has
the same architecture as the stripped B backbone.

| Setting | Deployed | Head | EMA | CPU seconds A → B | B/A | B prefix steps | Actual prefix B/A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 | 722 | 824 | 672 | .410 → .651 | 1.588 | 149 | .781 |
| H2 | 1,491 | 296 | 472 | 1.510 → 1.797 | 1.192 | 265 | 1.051 |
| H3 | 697 | 824 | 672 | .405 → .716 | 1.772 | 179 | 1.061 |
| T1 | 674 | 840 | 648 | .335 → .595 | 1.783 | 155 | .928 |
| T2 | 722 | 824 | 672 | .405 → .666 | 1.641 | 163 | .894 |
| T3 | 770 | 824 | 720 | .446 → .713 | 1.599 | 181 | .973 |
| T4 | 1,010 | 723 | 437 | .490 → .911 | 1.848 | 152 | .929 |
| X1 | 8,303 | 2,144 | 7,488 | 2.201 → 5.650 | 2.590 | 129 | 1.105 |
| X2 | 8,303 | 2,144 | 7,488 | 2.103 → 5.827 | 2.787 | 109 | .991 |

All A prefixes were 300 steps. A shorter B fit also sees fewer
examples. Elapsed optimizer time includes gradient instrumentation and
EMA updates, excludes validation and serialization, and varies by
machine. The 0.781–1.105 prefix ratios quantify imperfect matching.
Control C uses the same trainable head without the EMA cost. See the
[overhead intervals](results/jepa/overview/overhead.csv),
[individual CPU measurements](results/jepa/overview/cost.csv) and
[fit ledger](results/jepa/overview/fits.csv).

The [six first stages](results/jepa/overview/stages.csv) comprised
**558 fits, 167,400 updates, 2,678,400 presentations and 1,386
checkpoint snapshots**. Recorded CPU time was 958.70 s for updates,
193.56 s for inference including diagnostic outputs and 203.02 s for
scoring. Summed fit elapsed time was 1,028.82 s. The process high-water
mark was 425.6 MiB during fitting and 634.2 MiB across the first stages.
These are process measurements. They exclude the parent rerun,
development, fresh-wheel replay, independent audits and OS memory.

The archive audit checked 229,104 individual path or answer records
across methods, controls, budgets and reused panels. This is a count of
outputs checked, with substantial dependence. Each of the 45 joint
confirmation fits was exported and loaded into an ordinary model.
Removing the predictor and EMA left the recorded observable outputs and
current codes unchanged on **every** panel. No new NEXUS method or
inference-time head is required.

The [standalone checker](examples/check_jepa_backbones.py) ran a second
test in a separate directory with the installed package. The directory
contained only the verification script, three configurations, three
design indexes, three initial input files, one trusted digest record
and the 45 plain weight files. Without any training state, future
references or auxiliary networks, [all 135 panels](results/jepa/plain_inference.json)
matched their original prediction and current-code digests.

### When the same weights give different prediction digests

This [exploratory check](results/jepa/cpu_kernels.json.gz) applies to
inference on one Linux x86-64 host. We ran all 45 ordinary exports in
new processes, changing only PyTorch's requested CPU capability. The
[comparison](examples/compare_jepa_outputs.py) checks the weight files
and tensors before forecasting. The archived forecasts are read after
inference. These are previous model outputs, including their errors.

| Reported CPU capability | Exact models | Largest absolute change in a trajectory coordinate | Changed tree answer records |
| --- | ---: | ---: | ---: |
| AVX512, native | 45/45 | 0 | 0/2,880 |
| AVX2 | 45/45 | 0 | 0/2,880 |
| DEFAULT | 20/45 | 1.305 × 10⁻¹³ | 0/2,880 |

DEFAULT changed the digests of the rate, Duffing, particle and both
tree models at every seed. Of 5,093,120 binary64 path coordinates,
722,794 differed. Tree activations changed by up to 9.54 × 10⁻⁷.
All decoded tags, fields and expressions agreed. A digest alone
cannot quantify the discrepancy.
The original exact criterion still applies. This comparison sets no
tolerance and tests neither cross-platform training nor native Windows.

### Full replay and file-level audit

An [isolated wheel run](results/jepa/wheel_replay.json) repeated all
558 fits in a separate Linux environment, with 144 intentional partial
fits and restarts. The installed package used the original CPU dependency
versions and published CPU prefixes. The wheel digest and comparisons
are in the [validation record](results/jepa/validation.json).
Wall time was 1,674 s. Process high-water memory was 694 MiB.
This is same-code evidence. The baselines, reference equations and
registered measurements come from the original study.

* All 1,386 weight digests, 602 prediction payloads including controls,
  151 effects, observation hashes and per-seed tables matched. The three
  plots, standalone viewer and polar decomposition also matched byte
  for byte.
* [Decoded checkpoint comparison](results/jepa/decoded_state.json)
  found 803 byte-identical files. In 558 restart checkpoints the timing
  fields differed. A further 25 prefix files stored the same values
  with a different encoding. The only excluded log fields were seconds,
  tokens per second and per-update nanoseconds. Model, optimizer,
  scheduler, history and RNG values matched. Measurement timings inside
  the prediction containers also changed, so no entire compressed
  prediction file matched.
* [All 45 head-free state dictionaries](results/jepa/deployment.json)
  were byte-identical across runs. Rechecking their 135 model–panel
  combinations required no future states or predictor. The CLI, both
  NEXUS versions and a legacy evaluation matched the baseline examples.
  Another compatibility check restored the original 2,321 geometric
  and compositional checkpoints and verified file and tensor hashes.

### Installed wheel and extracted studies

At `f0aae44` the checkout passed all 906 tests. Running the same suite
from an extracted source ZIP with the installed package first on
the import path gave **904 passes and two failures**. The inherited
Academy II archive guard could miss the separate study root when it
lacked Git metadata. Both failures involved dummy test files. The
[corrected guard](blackstar/academy_ii/audit.py) uses one resolved-path
check for the reader and evaluator. It also recognizes a source study
by its project and Academy II configuration files. The
[regression tests](tests/test_academy_archive_paths.py) cover extracted
studies, Git worktrees, symlinks and unrelated directories. The
[packaging record](results/jepa/packaging.json) retains the original
failures and identifies the two changed library sources.

The [corrected wheel](results/jepa/packaging_replay.json) repeated the
entire experiment with the same 144 planned interruptions in
1,772 s wall time, using 689.8 MiB peak process memory. The per-stage
results and decoded comparisons matched the first wheel run. A
[second PR #6 replay](results/jepa/backward_replay.json) then used the
installed library with the auxiliary disabled. All 408 inherited fits,
139,200 updates, 1,061 weight digests, aggregate prediction digests and
both geodesic panels agreed with the original. 635 checkpoint files were
byte-identical. Both replays used the same CPU dependency versions and
contribute no additional seeds to the reported effects.

## Exploratory error decomposition

This analysis was added **after** the first scores. It changes no
selection, threshold or decision. For a candidate x and reference y,
write s = ‖x‖ and r = ‖y‖. Then

    ‖x − y‖² = (s − r)² + 2(sr − x·y).

The second term is the squared directional chord weighted by sr
when both radii are nonzero. The expression also holds at zero.
Sum each term over noninitial times and divide by the reference
squared norm sum. Their sum is the trajectory's squared NRMSE.
For readability divide both by that trajectory's NRMSE to allocate
the error itself, assigning zero to both at exact agreement.
Average only after this allocation. The
[calculation](examples/jepa_error_budget.py) checks the identity and
the original registered means for all [210 settings](results/jepa/polar_exploratory.csv).

| Setting | Radial contribution A → B | Directional contribution A → B | RMS radius ratio A → B |
| --- | ---: | ---: | ---: |
| H1 | .00725 → .00782 | 1.459 → 1.478 | .923 → .927 |
| H2 | .2821 → .2543 | .8313 → .8589 | .485 → .499 |
| H3 | <10⁻²⁸ in both | 1.432 → 1.432 | 1 → 1 |
| T1 | .0436 → .0436 | .4022 → .4016 | .992 → .992 |
| T2 | .00628 → .00600 | .619 → .634 | 1.032 → 1.033 |
| T3 | .00815 → .00804 | 1.440 → 1.441 | .960 → .960 |

The near-tie in H2 hides opposite movements, about −.028 radial and
+.028 directional. Both versions produced about half the reference
RMS radius. A prediction of zero for every future state would score
NRMSE 1 despite carrying no directional information. A low aggregate
error can therefore reward attenuation of a badly phased prediction.
The H1 and T2 shuffled controls also had smaller unweighted circular
errors than B, so attenuation alone does not explain those differences.
The decomposition is descriptive. Its two terms are coupled through
the predicted radius.

## What the encoders retain

This [exploratory audit](JEPA_PHASE_AUDIT.md) followed the first results.
It uses all 105 final harmonic models and the same released panels.
Each [record](results/jepa/phase_exploratory.json.gz) includes the
backbone and original output digests. No models changed.

**H1 retained its inputs.** Using the stored FP64 coefficients as exact
rationals, both affine matrices in each of the 35 raw context encoders
had full column rank. Each intervening tanh is strictly increasing on
the reals, so the composite map is injective. Applying the algebraic
inverse to the saved codes recovered the correct quadrant on all 8,960
model–input pairs across both panels. The largest coordinate error was
below 1.12×10⁻¹³. The 57.7% B probe result describes transfer of a
particular affine readout. The supplied inverse was never available to
a fitted model. The proof does not cover a normalized code or arbitrary
floating-point inputs.

**H3 retained different inputs.** The analogous 35 maps from action and
stiffness were injective too. Numerical inversion recovered those two
values to within 2.39×10⁻¹². Each of 17,920 comparisons against the
opposite point on the orbit gave identical codes. Direction was already
absent at the encoder input. These are repeated applications of a known
symmetry. They do not increase the number of independent groups.

**H2 had both reconstruction and propagation error.** The encoder has
a final dimension-reducing layer, so the rank argument does not apply.
Compare the archived free rollout f with r, the frozen autoencoder's
reconstruction of each true state y. This second path uses reference
states only for diagnosis. It cannot serve as a forecast. Each table
entry averages trajectory-level root errors on the joint panel.

| Steps included | Reconstruction r vs y, A → B | Decoded gap f vs r, A → B | Original f vs y, A → B |
| --- | ---: | ---: | ---: |
| 1 | .4378 → .4444 | .0292 → .0289 | .4366 → .4436 |
| 1–8 | .4382 → .4447 | .1484 → .1477 | .4682 → .4753 |
| 1–192 | .4385 → .4452 | .7457 → .7445 | 1.1135 → 1.1131 |

All three NRMSEs use the same reference norm. The first two columns
cannot be added. For B over 192 steps the mean **squared** normalized
error was 1.2400, comprising .1999 from reconstruction, .5586 from the
decoded gap and a signed cross term of +.4815. The paired reconstruction
change in root error was +.00663 [.00144, .01275]. The gap change was
−.00118 [−.03005, .03015]. These estimates use the original orbit and
seed grouping after looking at the outcomes. Neither isolates a causal
mechanism. Halving the RK4 step altered free predictions by only
8.22×10⁻⁷ for A and 5.66×10⁻⁷ for B in mean normalized RMS distance.
The discrepancy at those two resolutions was small compared with both
model errors. It gives no global guarantee of numerical accuracy.

## Decision and next tests

The extension is usable as a research option. The decision is to spend
the next compute budget on identifying the bottleneck before expanding
the model. Retain the current disabled default and avoid drawing
architectural conclusions from a single best score.

1. **Do the H1 losses compete for information?** On new amplitude groups
   compare a fixed-weight head with a predeclared gradient-norm-matched
   observable control. Hold update count and final practice constant.
   Score phase direction, energy and drift together. Retain shuffling.
2. **Would better reconstruction fix H2 forecasts?** Specify a
   reconstruction-only control and a comparison with identical decoder
   updates. Test the decoded gaps on new amplitudes and stiffnesses.
   Track radius ratios and reject phase gains that rely on unresolved
   winding.
3. **Are the target horizons informative?** On development-only groups
   estimate the predictive gain over persistence before choosing a lag.
   Test fresh groups at a fixed fraction of an orbital period and count
   the supplied period as additional information. For particles compare
   local edges that have identical endpoints but different neighbors.
4. **Can masked trees transfer below ceiling?** Vary the number of joint
   examples on new templates and include multiple plausible powers.
   Balance target shape diversity. Keep a deterministic control, exact
   coefficient check and whole-template resampling. Separate structure
   discovery from the supplied renderer.

These results measure the behavior of existing physics and mathematics
models under an extra training loss. They give no evidence for autonomous
law discovery or general reasoning.
