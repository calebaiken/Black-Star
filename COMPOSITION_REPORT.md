# What transferred in Black Star?

The largest improvements came from a supplied parse location and a
physical basis that matched the target law. Both have narrow scopes.
The plain tree reader missed an entire class of shifts. An
equivariant graph learned repulsion on an attractive system. A
policy that ranked legal derivations tied the best fixed search
orders. These findings concern bounded synthetic tasks.

[Development report and study commits](DEVELOPMENT_REPORT.md) ·
[Mathematical assumptions](COMPOSITION_ARCHITECTURE.md) ·
[Every paired estimate](results/composition/overview/contrasts.csv) ·
[Reproduction and offline viewer](COMPOSITION_REPRODUCTION.md)

A and B are the primary investigations. C and D test mechanical
foundations and finite proof search. E and F were designed after
A and B and preregistered separately on fresh data to investigate
two failures. All tables preserve the first results. The six studies
now serve as public regression cases.

## Study A · Structure, operand binding and arithmetic

A supplied parse tree made a large difference on unfamiliar layouts of
trained structures. **One structurally new combination defeated it.**
The tree network recovered all four operands on all 240 confirmation
attempts at `v a(v+b)^n`. It identified the outer product 240 times
and the inner shift zero times. It consistently routed to the wrong
calculus template. The five seeds share 48 underlying problems. In
contrast, the joint success rate was 480/480 on mixed layouts of the
three familiar families. The fixed parser and symbolic controls solved
both. Exact differentiation rules, copying and arithmetic are supplied
in this comparison.

[Protocol and endpoints](COMPOSITION_PROTOCOL.md) ·
[Pilot](results/composition/algebra/pilot/evaluation/analysis.json) ·
[Confirmation](results/composition/algebra/confirm/evaluation/analysis.json) ·
[Matched group scores](results/composition/algebra/confirm/evaluation/primary.json.gz)

The tables show unweighted paired means over fixed groups and seeds.
All columns after pilot refer to confirmation. Δ is first minus second.
The last column applies the registered strict mean direction, even when
the interval reaches or crosses zero. Each linked analysis includes raw
paired differences by seed, SD and grouped percentile intervals. These
are conditional estimates, with no multiple-comparison correction.

| ID | First − second | Pilot Δ | First | Second | Δ | 95% interval for Δ | Direction met |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| A1 | masked − raw | 0 | 0 | 0.0041667 | -0.0041667 | [-0.01875, 0] | no |
| A2 | grammar − masked | 0.22685 | 0.19375 | 0 | 0.19375 | [0.13542, 0.2563] | yes |
| A3 | tree − grammar | 0 | 0 | 0.025 | -0.025 | [-0.0875, 0] | no |
| A4 | tree − grammar | 0.77315 | 1 | 0.19375 | 0.80625 | [0.7437, 0.86458] | yes |
| A5 | masked strict − masked shuffle | 0 | 0 | 0 | 0 | [0, 0] | no |
| A6 | Small strict − Small shuffle | 0 | 0 | 0 | 0 | [0, 0] | no |
| A7 | multiply crossed − multiply aligned | -2.7735e7 | 0 | 1.0774e7 | -1.0774e7 | [-2.2201e7, 0] | yes |
| A8 | decrement crossed − decrement aligned | 0.82464 | 5.6857 | 1.9418 | 3.7439 | [-0.07462, 7.8988] | no |
| A9 | decrement degree − decrement crossed | -1.5321 | 0 | 5.6857 | -5.6857 | [-12.307, -0.76032] | yes |


A1–A5 use joint operand and switch accuracy. A3 alone uses the withheld
composition. A6 uses equivalent derivatives on the layout panel. All
are fractions, higher is better. A7–A9 use absolute error on the large
signed grid before rounding, lower is better. The arithmetic bootstrap
samples seeds and unsigned levels of a and n, keeping signs and the two
nuisance magnitudes together. The layout bootstrap keeps family counts
fixed and all related syntax views out of the primary denominator.

### What the comparisons isolate

* **Scope of transfer.** Across all stages the 1,712 source groups
  and their derivatives gave 3,424 distinct canonical polynomials.
  No collision was found against 6,263 prior canonical keys. There
  were 18 training, 18 validation and 48 test layouts after collapsing
  digit runs and replacing letters. Only the composition panel adds
  a new commutative shape. A new magnitude or an unfamiliar ordering
  alone does not test structural recombination.
* **Constraints.** On the layout panel, masked and grammar use the
  same logits. Each got 83.33% of switch pairs right. Whole-operand
  recovery rose from zero to 28.13% and joint accuracy reached 19.38%.
  The exact grammar still lets the model put a four-digit coefficient
  into an exponent slot. Only 47.92% returned a derivative. An abstention
  counts as an unsuccessful attempt in this endpoint.
* **Views.** Reordering a layout case lost 14.79% and gained 16.04%
  of all grammar attempts. The net change of 1.25 percentage points
  hides both effects. Renaming changed none of its successes. The tree
  retained all layout successes under both interventions. On the
  simultaneous-negative, larger-magnitude, larger-degree and rational
  panels it got every joint assignment right. These are all familiar
  operator trees with altered leaves. The symbolic and exact-template
  controls are ceilings inside the supported language.
* **Coverage.** Confirmation keeps 193,536 derivative responses across
  methods, snapshots and views. Of these, 24,692 were equivalent, 58,551
  wrong, 87,536 abstained, 15,256 had unsupported answers, 7,476 were
  malformed and 25 reached the decoding limit. These correlated totals
  are a bookkeeping check. They do not estimate accuracy of a single
  method. The 2,304 off-task responses are separate.
* **Curriculum.** For a given reader and seed, only the order of the
  first 240 minibatches changes. The common final 60 batches equalize
  recent practice. The masked strict and shuffled arms both finished
  at zero layout joint accuracy, as did both Small arms on equivalent
  answers. Floor effects limit any inference about ordering. On validation,
  masked strict power accuracy averaged 7.5% at its pre-block peak,
  0% immediately before common practice and 15% after. Product moved
  from a 21.25% peak to 3.75% to 0%. Shuffled masked power moved from
  16.25% to 7.5% to 6.25%. The tree reached 100% for all three families
  in validation. The validation metric requires every tag including
  both routing bits. The causal baseline got no exact validation matches.
  See [all four orders](results/composition/algebra/confirm/evaluation/retention.csv).
* **Primitive errors.** The crossed and factor-only multiplication
  fits were exact on the scale grid. Three aligned fits also succeeded,
  while seeds 311 and 314 produced very large errors. Two runs drive
  A7. The signed-grid decrement comparison went in the opposite direction
  to the prediction. Crossed NAU had MAE 5.686 and rounded accuracy
  6.25%, versus 1.942 and 32.08% aligned. Supplying only degree and
  intercept removed that error. The same omission of a prevents product
  learning. Least squares on the linear inputs had product MAE 58,760.5,
  and decrement MAE below 10⁻¹². A supplied product column brought
  product MAE below 2×10⁻¹¹. These are controls on the representation.
* **Rounding.** No crossed or aligned decrement changed integer output
  when reevaluating its fitted binary coefficients over exact rationals.
  The nuisance weights amplify at large magnitudes. The mean crossed
  decrement margin was −5.186. Aligned multiplication had 1,064 FP32
  versus rational integer flips across 3,840 scale trials. A flip need
  not correct the answer. With exact parsing, crossed neural arithmetic
  solved 8.75% of layout cases. Restricting multiplication to a,n and
  decrement to n,1 gave 100% on layout and composition, yet only 56.25%
  on half-integer coefficients. Integer rounding cannot express a
  nonintegral product. With the learned tree, even restricted arithmetic
  left composition at zero.

[Paired syntax views](results/composition/algebra/confirm/evaluation/reader_means.csv)
· [Outcome bins](results/composition/algebra/confirm/evaluation/outcomes.json.gz)
· [Raw error summaries](results/composition/algebra/confirm/evaluation/arithmetic.csv)
· [Fitted coefficients](results/composition/algebra/confirm/evaluation/weights.json)


## Study B · Dynamics with supplied physical structure

[Registered comparisons](COMPOSITION_PROTOCOL.md) ·
[Pilot](results/composition/physics/pilot/evaluation/analysis.json) ·
[Confirmation](results/composition/physics/confirm/evaluation/analysis.json) ·
[All seed rows](results/composition/physics/confirm/evaluation/per_seed.csv)

All B contrasts favor a negative Δ. B1–B4 use large-amplitude Duffing
state NRMSE. B5 measures direct absolute rate error at large action on the
unit clock. B6 uses its circular MSE. B7 holds out harmonic stiffness and
B8 holds out stiffness and amplitude, both scored on direct rate error.
B9–B11 use state NRMSE for the new interaction exponent, larger graph scale
and unseen star topology respectively. B4 alone matches training force
calls. Other primary comparisons use equal updates and examples.

| ID | First − second | Pilot Δ | First | Second | Δ | 95% interval for Δ | Direction met |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| B1 | force tail − force bounded | -2.907 | 0.87375 | 4.7773 | -3.9036 | [-4.6947, -3.1162] | yes |
| B2 | force hybrid − force augmented | -3.2588 | 0.52978 | 4.8733 | -4.3435 | [-5.1284, -3.5799] | yes |
| B3 | force polynomial − force hybrid | -0.43796 | 0.027448 | 0.52978 | -0.50233 | [-0.62755, -0.36546] | yes |
| B4 | rollout hybrid − force hybrid | 0.69674 | 1.1981 | 0.52978 | 0.66829 | [0.55552, 0.78553] | no |
| B5 | unit derivative − unit energy | 0.069784 | 0.30063 | 0.30265 | -0.0020215 | [-0.036755, 0.031234] | yes |
| B6 | unit multi − unit short | 0.0096146 | 1.9677 | 1.9589 | 0.0088544 | [-0.003485, 0.023022] | no |
| B7 | variable frequency − variable derivative | 0.0020325 | 0.078528 | 0.076562 | 0.0019668 | [-0.0020336, 0.0062648] | no |
| B8 | variable context − variable frequency | -0.14257 | 0.080226 | 0.20216 | -0.12194 | [-0.15806, -0.087457] | yes |
| B9 | graph potential − graph message | -0.21152 | 0.19491 | 0.39387 | -0.19896 | [-0.27734, -0.13097] | yes |
| B10 | graph symmetric − graph directed | 1.5009 | 24.424 | 27.481 | -3.0578 | [-9.3579, 0.4909] | yes |
| B11 | graph potential − graph symmetric | 0.00059673 | 0.054144 | 0.055986 | -0.0018426 | [-0.0064351, 0.00079265] | yes |


### Duffing · A useful constraint still permits the wrong law

| Force fit or control | Parameters | ID NRMSE | Scale NRMSE | Fraction above 3 | Mean absolute true energy drift | Learned drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bounded | 672 | 0.1173 | 4.777 | 0.7458 | 64,840 | 0.0082 |
| Bounded plus two features | 674 | 0.0953 | 4.873 | 0.7750 | 67,960 | 0.0084 |
| True quartic tail | 672 | 0.0572 | 0.8738 | 0 | 0.2301 | 0.0169 |
| Learned positive polynomial | 2 | 0.0061 | 0.0274 | 0 | 0.0301 | 0.0210 |
| Polynomial plus bounded correction | 674 | 0.0664 | 0.5298 | 0 | 0.1405 | 0.0187 |
| True force, Verlet h | 0 | 0.0118 | 0.0628 | 0 | 0.0212 | — |
| True force, Verlet h/2 | 0 | 0.0029 | 0.0156 | 0 | 0.0053 | — |

The last three columns use larger amplitudes, four phases per group and
five seeds for the learned arms. Crossing 3 means ever reaching |q| > 3
within 19.2 units. The true system cannot reach it from these starts.
The bounded force model shows why small learned energy drift offers
little reassurance about the true motion.

The best force model has the exact two-term basis supplied. Its mean
quadratic and quartic multipliers were 1.00248 and 0.99018 against
1 and 1. The hybrid averaged 0.77989 and 0.91471. A learned correction
can fit part of the in-range force, so those coefficients have a different
interpretation. The true quartic tail also supplies privileged information.
All coercive maps stayed within their continuous position estimates over
these finite steps. The continuous guarantee depends on the assumptions
in [the derivation](COMPOSITION_ARCHITECTURE.md). It does not follow from this test.

The polynomial fit beat the true-law integrator at h=0.1 on this waveform
metric. Halving the step reversed that comparison. A small coefficient
bias can compensate for numerical phase error. This result cannot identify
a more accurate force than the known law.

**Escape witnesses.** The fixed selection rule chose one large excursion
per original bounded fit across the two losses. The rational ray cover
certified continuous escape on 6/6 pilot and 10/10 confirmation selections.
The same weights entered a separately coded chain rule and DOP853 check.
Tightened confirmation paths changed by at most 4.59×10⁻⁹. Refining
Verlet from h to h/2 to h/4 reduced maximum discrepancies from roughly
0.13 to 0.033 to 0.0082. The verified statement concerns the whole
continuous ray at each selected start. It gives neither an escape rate
for other starts nor a proof that a bounded potential must escape.
[Evidence and all starts](results/composition/physics/confirm/evaluation/witnesses.json)

### Harmonic motion · Frequency and conservation separate cleanly

The unit energy and derivative arms kept mean true energy drift below
7×10⁻¹⁵ on larger amplitudes. They still accumulated mean absolute phase
drifts of 5.81 and 5.77 radians in 19.2 units. A stationary control had
exactly zero energy drift and missed 19.2 radians. The unit rate regression
reduced direct error to 0.123. Giving it amplitude independence reduced
that to 3.69×10⁻⁵. The supplied linear energy fit H=cI recovered c=1.
The same slope fit ignores changing k and missed the joint-shift frequency
by 0.454. Directly conditioning on k alone reduced that error to 0.0802
but left 0.779 state NRMSE. The exact rotation's corresponding NRMSE
was 5.53×10⁻¹⁵. The phase-accurate controls have access to the rate law
or its linear form.

B5 changed sign between stages, and the interval includes zero. B6
did not support a benefit from the four-horizon loss. B7 also failed
to show an advantage for direct frequency supervision over derivative
supervision on unseen k. The larger B8 effect supplies the true lack
of amplitude dependence for this system. Nonlinear oscillators can have
an action-dependent rate.

### Graphs · An extrapolation failure despite symmetry

| 1,010 parameters each | ID | Larger n | Stars | New α | Larger scale | Exponential kernel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MessageGraph | 0.1452 | 0.1365 | 0.1926 | 0.3939 | **0.2015** | 0.1625 |
| Directed | 0.0563 | 0.0510 | 0.0567 | 0.2060 | 27.48 | 0.1106 |
| Symmetric | 0.0558 | 0.0511 | 0.0560 | 0.2071 | 24.42 | 0.1102 |
| Potential | 0.0538 | 0.0486 | 0.0541 | 0.1949 | 14.27 | 0.1114 |

These are last-weight rollout NRMSEs. The potential model improved over
MessageGraph on the new law parameter and on stars. B10 and B11 both
reversed their pilot directions and their confirmation intervals include
zero. The scale panel gives the opposite practical ranking. One-step
normalized errors of 0.0472 for potential and 0.00877 for MessageGraph
grew to 14.27 and 0.2015 over 80 steps. The true-law control reached
0.000279 and its half-step version 0.0000697. The energy gradient of
a general invariant scalar need not restore widely separated particles.

An exploratory tail check from the released trajectory metrics found
161 of 240 potential predictions with NRMSE above one, median 3.94,
maximum 195.27. The count includes five replicates of 48 configurations.
None exceeded one for MessageGraph. The symmetric force had mean angular
momentum drift 7.49×10⁻¹³ on scale but mean symplectic defect 3.25×10⁻⁴.
For the potential model these were 2.37×10⁻¹³ and 1.44×10⁻¹⁶.
The registered applicable screens across systems passed with maximum
normalized force and map defects of 5.98×10⁻¹⁶ and 5.35×10⁻¹⁶,
symplectic defect 4.45×10⁻¹⁶ or less, and reversal RMSE below 6.48×10⁻¹⁶.
MessageGraph reached 0.481 normalized force defect on the independent
symmetry fixtures. [All transformations](results/composition/physics/confirm/evaluation/symmetry.csv)

Two different forces share every visible input on the kernel challenge.
The mean half-separation lower bound for one prediction on both was
0.01771 in raw state RMSE. Potential gave 0.01733 on the familiar kernel
and 0.03867 on the unseen one, averaging 0.02800. The predictor cannot
select a hidden kernel deterministically from that initial observation.
These paired worlds count once. The held-out α experiment instead
provides α explicitly.

### Budget sensitivity

The hybrid rollout minus force comparison was **+0.6683** at equal force
calls. Rollout training used just 75 updates there. At equal updates
it was **−0.02384** [−0.03251, −0.01509], using four times as many
force evaluations and state targets. At the approximate CPU prefixes
(76 and 189 updates) the difference was **+0.3538**. A ranking without
a budget convention would be misleading.

The other CPU-prefix differences for B1–B3 were −3.962, −4.202 and
−0.8143. B5–B8 gave +0.00052, +0.0226, +0.00272 and −0.1229. B9–B11
gave −0.2112, −2.721 and +0.00429. B5 and B11 reverse the signs of
their primary differences. Prefixes used 76–300 updates. Average actual
CPU times per prefix were 0.181–0.199 s for Duffing, 0.189–0.229 s
for unit motion, 0.182–0.215 s for variable k, and 0.356–0.385 s for
graphs. Matching the pilot median cost is approximate. Backpropagation
through forces, number of supervised coordinates, and model sizes
differ. [Every budget and seed](results/composition/physics/confirm/evaluation/budgets.csv)


## Study C · Projection, intrinsic motion and chart integration

[Protocol](COMPOSITION_PROTOCOL.md) ·
[Pilot](results/composition/manifold/pilot/analysis.json) ·
[Confirmation](results/composition/manifold/confirm/analysis.json) ·
[All measurements](results/composition/manifold/confirm/paths.csv)

At 32 steps, intrinsic minus projected NRMSE was −0.10994 in pilot
and **−0.12660** [−0.14508, −0.10526] in confirmation (C1).
Rescaling the projected velocity to its initial speed instead gave
−0.10397 in pilot and **−0.11958** [−0.13689, −0.09956] in confirmation
(C2). Both registered directions held. The intervals enumerate whole
blocks of starting conditions. There are five confirmation blocks
with four S¹ and four S² starts each, 40 physical starts in total.

| Algorithm | 16 steps | 32 steps | 64 steps |
| --- | ---: | ---: | ---: |
| Ambient linear motion | 1.670 | 1.630 | 1.611 |
| Normalize and project | 0.2256 | 0.1266 | 0.06785 |
| Also restore speed | 0.02808 | 0.007019 | 0.001745 |
| Exact geodesic | 6.03×10⁻¹⁶ | 1.03×10⁻¹⁵ | 2.13×10⁻¹⁵ |
| Local metric RK4 on S² only | 4.58×10⁻⁵ | 2.29×10⁻⁶ | 1.41×10⁻⁷ |

Entries are means of path NRMSE. The last row isolates the nonconstant
metric, with 20 starts. The spherical RK4 errors decreased by factors
of about 20 and 16 on refinement. At 32 steps a spherical path changed
charts 2.25 times on average. Projection retained only 87.0% of the
original speed at the end on average. The [speed formula](COMPOSITION_ARCHITECTURE.md)
matches every recorded projection trajectory. Free ambient linear
motion kept speed perfectly but left the sphere. A distance along the
sphere is undefined for these off-manifold predictions.

The first pre-score comparison of adaptive references failed its
refinement screen. After tightening both solvers the maximum refined
change across pilot and confirmation was 2.56×10⁻¹¹ or less. The
maximum difference from the analytic control was below 2.58×10⁻¹².
The largest intrinsic NRMSE was 6.72×10⁻¹⁵ or less. The exponential
arm is an exact supplied solution. These checks concern free motion
on round spheres and local metric equations. They supply no evidence
about a learned metric, general curvature or nonintegrable dynamics.

## Study D · Bounded derivation search

[Protocol](COMPOSITION_PROTOCOL.md) ·
[Pilot](results/composition/proof/pilot/evaluation/analysis.json) ·
[Confirmation](results/composition/proof/confirm/evaluation/analysis.json) ·
[Proof traces](results/composition/proof/confirm/evaluation/traces.json.gz)

| ID | First − second | Pilot Δ | First | Second | Δ | 95% interval for Δ | Direction met |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| D1 | learned − outer | 0.7 | 0.8 | 0 | 0.8 | [0.8, 0.8] | yes |
| D2 | learned − inner | 0 | 0.8 | 0.8 | 0 | [0, 0] | no |
| D3 | learned − compact | 0 | 0.8 | 0.8 | 0 | [0, 0] | no |


Every learned seed solved 48/60 problems. Both innermost and compact
matched it. Outermost solved none at the nine-node limit. The 1,320
parameter imitation policy reached 100% validation recommendation
agreement after 300 updates. It showed **no advantage over the stronger
deterministic orderings**. The learned, inner and compact methods had
the same success rates at 4, 6 and 8 verifier calls (0%, 60% and 80%).
Each averaged 6.6 calls per search. Successful solutions averaged six
steps. All twenty percent left unsolved by these three methods came
from the chain family. Each new family contributed just one commutative
shape. The degenerate intervals reflect identical outcomes across
seeds and examples within those fixed strata. They do not quantify
uncertainty for new shapes.

The three deterministic traversals each ran once per group. Over all
480 confirmation searches, 336 reached the goal and 144 exhausted
the node budget. All 3,312 checks on proposed steps verified. There
were no rejected calls in this generated sample. Separate regression
tests cover wrong identities, false rule attribution and inconclusive
edges. A verified intermediate step alone does not satisfy the terminal
condition. The policy selected an ordering over a supplied rule library.
This is a finite imitation and search experiment.

## Study E · Does the reader need a local view?

[Protocol](COMPOSITION_PROTOCOL.md) ·
[Pilot](results/composition/locality/pilot/evaluation/analysis.json) ·
[Confirmation](results/composition/locality/confirm/evaluation/analysis.json) ·
[Individual seeds](results/composition/locality/confirm/evaluation/per_seed.csv)

We registered E after observing A. We excluded 10,532 historical keys
and reserved 2,976 new distinct input and derivative keys for 1,488
problems across stages. E tests recognition of the two operations and
copying of all four fields. All arms receive a parsed tree. E1 and E4
measure shift detection. E2 and E3 require all six decisions. E1–E3 use
the previously absent combination of inner shift and outer product.
E4 uses a new cubic base with equal numbers of shifted and unshifted
expressions. Higher is better.

| ID | First − second | Pilot Δ | First | Second | Δ | 95% interval for Δ | Direction met |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| E1 | subtree − global | 1 | 1 | 0 | 1 | [1, 1] | yes |
| E2 | subtree − global | 1 | 0.9 | 0 | 0.9 | [0.7, 1] | yes |
| E3 | subtree − focus | 0 | 0.9 | 0.9 | 0 | [0, 0] | no |
| E4 | subtree − global | 0.5 | 1 | 0.5 | 0.5 | [0.5, 0.5] | yes |



The global reader missed all 320 shift decisions on the combination
panel. It never predicted a shift on the balanced cubic panel either.
Both localized readers got **all 640 shift decisions** right per arm
across those panels. All models achieved perfect joint accuracy on
familiar combinations in new layouts. On the two harder panels the
localized readers reached 288/320 and 304/320 joint accuracy. All
their errors came from the outer product flag in seed 711, with joint
rates 0.50 and 0.75. Seeds 712–715 were perfect. Every test panel has
only 64 underlying problems and four fixed templates.

Giving the readout the power's location sufficed here. Isolating its
subtree added no measured gain. All three methods used 8,303 parameters
and 163,190 supervised tags per confirmation fit. Mean CPU time for
300 updates was 1.12 s for global, 2.07 s for focus and 1.77 s for
subtree. A learned locator, a compute-matched control, multiple powers
and end-to-end derivative generation remain open tests. The data do
not distinguish a local algorithm from a shortcut on these templates.

## Study F · Does learned repulsion explain large graph errors?

[Protocol](COMPOSITION_PROTOCOL.md) ·
[Pilot](results/composition/restoring/pilot/evaluation/analysis.json) ·
[Confirmation](results/composition/restoring/confirm/evaluation/analysis.json) ·
[Group means](results/composition/restoring/confirm/evaluation/means.csv) ·
[Costs](results/composition/restoring/confirm/evaluation/budgets.csv)

F follows B on 1,108 new shapes disjoint from 2,452 prior ones even
after uniform rescaling. Lower rollout state NRMSE is better. F1, F2
and F4 use the scale panel. F3 uses still larger separations. F5 uses
the unseen parameter α=1.5 at ordinary distances. Each confirmation
panel has 48 configurations spanning three to six particles. The
uncertainty calculation keeps each trajectory together and pairs
methods by seed and configuration.

| ID | First − second | Pilot Δ | First | Second | Δ | 95% interval for Δ | Direction met |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| F1 | graph positive − graph offset | -4.6634 | 0.3089 | 6.3581 | -6.0492 | [-10.121, -2.6515] | yes |
| F2 | graph clipped − graph signed | -12.533 | 0.77789 | 10.594 | -9.8156 | [-18.201, -4.144] | yes |
| F3 | graph positive − graph signed | -61.928 | 0.70549 | 42.074 | -41.368 | [-74.277, -19.021] | yes |
| F4 | graph positive − graph message | 0.082114 | 0.3089 | 0.20652 | 0.10239 | [0.057563, 0.15256] | no |
| F5 | graph positive − graph signed | -0.026115 | 0.15956 | 0.18986 | -0.0303 | [-0.036718, -0.024371] | yes |



| Head or supplied solver | ID | Unseen α | Scale | Far |
| --- | ---: | ---: | ---: | ---: |
| Signed | 0.0551 | 0.1899 | 10.594 | 42.074 |
| Same weights, clipped | 0.0551 | 0.1899 | 0.778 | 1.175 |
| Signed plus offset | 0.0550 | 0.1896 | 6.358 | 26.806 |
| Positive | 0.0559 | **0.1596** | 0.309 | 0.705 |
| MessageGraph | 0.1405 | 0.3611 | **0.207** | **0.241** |
| True law, Verlet | 0.000405 | 0.000303 | 0.000265 | 0.000177 |
| True law, half step | 0.000101 | 0.000076 | 0.000066 | 0.000044 |

At scale, 74.2% of signed trajectories contained a negative pair
coefficient. On 57.1% the total force virial was positive at least
once. At far distances both fractions reached 100%. The mean maximum
centered radius relative to its start was 19.2 at scale and 67.7
on far. Clipping those same weights removed outward virials and
reduced these ratios to 1.046 and 1.041. It left ID and unseen-α
scores unchanged. The same-weight intervention directly implicates
repulsive predictions for this strictly attractive law. The changes
compound along each trajectory. This comparison cannot identify an
individual edge as the sole cause of an error.

The trained positive head beat the locally matched offset. It still
lost to MessageGraph at large distances. On scale it had mean linear
and angular momentum drift below 8×10⁻¹⁶, while MessageGraph reached
0.281 and 0.181. Yet its mean true energy drift was 0.481 versus 0.306
and its mean symplectic defect was 5.71×10⁻⁵. The largest normalized
equivariance defect among guaranteed maps in confirmation was
5.62×10⁻¹⁶ or less. The sign intervention respects central symmetry.
It gives no general energy, symplecticity or confinement guarantee.

Each trained arm had 1,010 parameters, 4,800 force examples and 300
updates. The approximate CPU comparison used 300 updates for
MessageGraph, 236 for signed and clipped, 226 for offset and 224 for
positive. The five differences in order were −6.532, −7.204, −32.701,
+0.106 and −0.0213. Every direction persisted. Each learned rollout
used 160 force calls. The clipped arm incurred extra evaluation costs
and no new training cost.

### Numerical reference checks for B and F

Across smoke, pilot and confirmation, [B](results/composition/physics/design/index.json)
records 117 blocks of adaptive reference solves with 89,685 tight and
53,739 comparison right-hand-side calls. The largest difference on
refinement was 5.94×10⁻⁹ or less. On 42 blocks with an analytic check
the maximum discrepancy was below 3.39×10⁻¹¹. The graph force check
agreed to 8.89×10⁻¹⁶ or better on 63 blocks.
[F](results/composition/restoring/design/index.json) used a further 48
blocks and 30,891 plus 19,341 calls. Its maximum refinement change was
9.99×10⁻⁹ or less and the force discrepancy below 8.89×10⁻¹⁶. Calls
operate on batches. A tighter integration is a convergence check.
Analytic and independently implemented force comparisons give separate
evidence. None of these checks constitutes external replication.
