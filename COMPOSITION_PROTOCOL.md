# Geometric and compositional intelligence · registered studies

This work branches from [the audited geometric tip](results/composition/baseline.json)
at `096953f7919a5e28cdff254b69debf24798eb3a1`. The five open proposals
beneath it supply verification, transfer, Academy II, the operand follow-up
and geometric mechanics. Version 0.5.0 stays unchanged.

## Common decisions

Use one CPU thread, PyTorch deterministic algorithms, sequential fits and
the existing `training.fit` loop. Use AdamW (default betas, ε and weight
decay), global norm clip 1, batch 16, constant rate and no early stopping.
Evaluate last weights for primary comparisons. Only separate smoke data
can be used for debugging. Commit each generator, design, hypotheses,
inference, scoring and analysis before its first pilot fit. Freeze all
pilot and confirmation weights before opening test scores for that study.
Any confirmation compute prefixes come solely from pilot CPU measurements.
Preserve the first results. Record amendments and any exploratory work.
Commitments are public and procedural. No external blinding is claimed.

A contrast subtracts the second arm from the first within seed and group.
Report the arithmetic mean, all paired seed differences and sample SD
across seeds. The registered direction is met on this fixed confirmation
sample only for a strict improvement of the mean with complete primary
coverage. A tie or unresolved comparison does not support it. Pilot means
do not affect this rule. Use 4,000 paired percentile bootstrap draws,
resampling seeds and groups independently with replacement. Use the same
group draw across drawn seeds and arms. Keep paired views together.
Stratification is specified per study. Report 2.5% and 97.5% endpoints.
These descriptive intervals are conditional on the training data, systems
and software. Five seeds cannot resolve small training effects reliably.
There is no adjustment for multiplicity or claim of statistical significance.

Record seed, initial and final model digests, version, data and order hashes,
effective exposures, supervised labels, rates, clipping, optimizer steps,
RNG states, validation curves and checkpoint hashes. Store weights, full
histories and raw inference under a new ignored `runs/` root. Publish compact
records, including every failed outcome. Record process CPU time from sampling
through optimizer update, elapsed time and peak process memory. Exclude
validation and disk checkpoints from the update timer. Sequential fits in
one interpreter share its high-water mark. Target less than 2 GiB, stop
at a measured 3 GiB. Repeatability on the same stack, independent reference
checks, new training seeds and outside replication are separate evidence.

## A · Can a reader recombine two learned choices?

[Design commit](https://github.com/calebaiken/Black-Star/commit/0e2e7137075abc7d3af5543236473c083223f842)
· [Configuration](configs/composition_algebra.json)
· [Checksums](results/composition/algebra/design/index.json)
· [Population generator](blackstar/composition/algebra_data.py)
· [Models](blackstar/composition/readers.py)

All variables are real and dimensionless. The task is to differentiate
`v^m g(v)`. Two bits select the supplied operations.

| Family | Shift s | Product m | g(v) | Role |
| --- | ---: | ---: | --- | --- |
| power | 0 | 0 | a vⁿ + b | train, validate, test |
| shift | 1 | 0 | a (v + b)ⁿ | train, validate, test |
| product | 0 | 1 | a vⁿ + b | train, validate, test |
| composition | 1 | 1 | a (v + b)ⁿ | held out throughout fitting |

The outer product is with v itself. All four factors and their placement
are known to the rule library. The learned readers decide both bits and
select a, n, b and v. The fixed renderer supplies the chain, power and
product rules, including reconstruction of g when m=1. Its main comparison
uses exact multiplication and decrement. A separate comparison substitutes
independently supervised neural arithmetic. Neither route is an example of
learning the calculus rules from scratch.

### Holdouts and reference labels

Use disjoint catalogues for smoke (399), pilot (301–303) and confirmation
(311–315). A stage shares data across seeds. Freeze the expanded rational
coefficients from the binomial theorem and coefficient-wise differentiation,
alongside an independent reconstruction by the bounded answer grader.
Exclude exact canonical input or derivative collisions even across roles,
stages, commutations, variable names and additive constants that vanish
during differentiation. Compare to [historical keys](results/composition/algebra/prior.json.gz)
from Dynamics, transfer, width and sensitivity probes, Academy II and
the external Academy panels. Use prior data solely for exclusions.

* Each full stage trains on 160 examples per family, with 16 more for
  validation. Magnitudes of a and b range from 5000 to 8999, n from 2 to 6.
  The training sign pairs are (++), (−+) and (+−). Variables are x and t.
  Training ties the orders of multiplication and addition, either both
  standard or both reversed. Validation adds outer parentheses.
* Evaluate the two previously unseen mixed orders for every family.
  Check disjoint strings after replacing whole digit runs by one marker
  and all variables by one symbol. Record the overlap of commutative tree
  shapes separately. Only composition is an unseen tree after ignoring
  names, values, parenthesization and commutative order. The smoke and
  pilot stages share the structural design. No new syntax claim extends
  beyond the contrast with training.
* The confirmation has 32 ordinary `layout` cases per trained family and
  16 each for the simultaneous-negative, larger-coefficient (50000–89999),
  degree (7–9) and half-integer coefficient shifts. Add 48 composition cases.
  The pilot uses 24, 12 and 36 respectively. Each group contributes its
  anchor once. Separately score a renamed view (w or z) and a reordered
  view with only the syntax changed. Compare changes within group. No view
  increases the primary denominator.
* Indecomposable syntax, out-of-language inputs, failed decoding, missing
  EOS and abstention have explicit statuses. The fixed off-task fixtures
  in the scorer measure scope separately. No response is repaired or
  discarded. A wrong or absent answer scores zero for all-input correctness.
  Unsupported syntax makes no mathematical truth claim.

### Readers and matched practice

Use FP32. The existing noncausal 64-wide, two-block, four-head tagger
predicts the five historical roles. The first and last control positions
predict s and m with labels 0 and 1. An illegal route is an abstention.
No answer digits enter the reader. Compare these paths.

| Path | Supplied structure and access |
| --- | --- |
| raw | Original tokens, copy selected spans |
| masked | Replace digits by zero and variable names by x for the classifier. Copy from the original string. |
| grammar | Same masked logits. Supply lexical grouping and exactly one signed number per role. Choose the highest-scoring permutation of the three numbers and restrict both switches to binary labels. |
| tree | Exact typed parse including numeric spans and operator slots. Six rounds of shared 32-channel messages on the tree. Merge the two directions of operand order at + and ×. Learn the leaf tags and route bits. |
| exact | Match a supplied AST library to obtain all fields and switches. |
| symbolic | Bounded SENTINEL input grammar and SymPy differentiation. |
| Small | Existing 64-wide two-block causal baseline, 128-token context, answer-only training, greedy limit 64 tokens including EOS. |

Every prompt passes the same syntax and single-variable scope check. Token
and direct models receive no AST or family label. Grammar is a postprocessor
of masked scores. Treat it as paired with that fit. Grade final expressions
by exact rational coefficient agreement with the reference. Record exact
text, token-role matches, each field and bit, complete fields, and **joint**
correctness of all four fields and both bits. Correct derivative text alone
does not establish that b was read correctly. On valid derivative inputs,
measure solver and rule controls alongside failures of the learned paths.

Use 300 updates, 10 passes, rate 0.002 for all readers and 0.0005515 for
Small. Share initialization for compatible models. Cross the masked reader
and Small with four orderings. Train the raw and tree arms only in shuffle
order. Move intact homogeneous minibatches. Preserve within-family batch
order, exact row multiplicity, supervised tokens and total rate exposure
within an architecture. Shuffle, strict (power then shift then product),
reverse and cyclic orders apply only to the first 240 batches. All four
end in the **same 60 interleaved batches**, two full passes. Measure validation
every 20 updates. For each family report peak accuracy through step 240,
its drop to step 240 and its drop to step 300, using the same pre-block
peak. Negative drop denotes an improvement over that peak. Use full tag
sequence accuracy including switches for readers and exact answer accuracy
for Small. Also record test accuracy before and after common practice on
the same frozen groups. No comparison selects a checkpoint.

### Independent primitive experiments

[Units and controls](blackstar/composition/arithmetic.py) use x = [a,n,b,1].
A fresh initialization of the existing NMU or NAU has one supervised
head and one frozen head. Multiplication and decrement receive separate
fits, gradient clips and losses. Neither sees a product or decrement in
its inputs. Train on 640 rows, the Cartesian product of ten unsigned
a magnitudes (11–99), four n magnitudes (2–5), two b magnitudes (2 and 7)
and all eight signs. Use 600 updates or 15 passes at 0.03. Divide the
residual by 500 for multiplication and 6 for decrement. Add a sparsity
penalty on active columns, ramping linearly from zero at 25% of the
budget to 0.005 at 75%. Project weights as in the existing units.

* `aligned` replaces the nuisance sign by the sign of n in training only.
  This duplicates rows. `crossed` uses the full factorial. Both retain
  the same row indices, absolute magnitudes, a, n and labels.
* `degree` permits n and the intercept only. For multiplication this is
  a deliberately insufficient input. `factors` permits only a and n for
  multiplication. Suppress omitted coordinates with the identity for
  each operation. Report the effective columns alongside parameter count.
* Fit full-rank FP64 least squares to the crossed training matrix with and
  without a supplied product column. Include exact integer operations.
  The supplied column already performs multiplication.
* Validation uses |n|=6. Both tests have |n|=7–10. `transfer` uses magnitudes
  100–499 for a and 3 or 6 for b. `scale` uses 5000–8999 for a and
  5171 or 8123 for b. Each panel has 768 rows with 12 unsigned a values.
  Repeated degree labels are intentional. Report raw signed, absolute
  and RMS errors, fraction rounded correctly (nearest, ties to even),
  margin `0.5−|prediction−target|` and distance to the nearest half-integer.
  Compare the fitted binary coefficients evaluated as exact fractions to
  FP32 forward arithmetic. Do not infer a real-domain error bound from a
  finite grid. On derivative queries report learned arithmetic on exact
  and predicted operands. Integer rounding is deliberately out of scope
  for some half-integer products. Report this split separately.

### Primary comparisons for A

All scores refer to the anchor at the last update. The first six use
shuffle except where an early order is named. Higher is better on A1–A6.
Lower is better on A7–A9. Other comparisons, including the paired syntax
views, common-block recovery and intermediate weights, are secondary.

| ID | First minus second | Group set and endpoint |
| --- | --- | --- |
| A1 | masked − raw | layout, joint |
| A2 | grammar − masked | layout, joint |
| A3 | tree − grammar | composition, joint |
| A4 | tree − grammar | layout, joint |
| A5 | masked strict − masked shuffle | layout, joint |
| A6 | Small strict − Small shuffle | layout, equivalent derivative |
| A7 | crossed − aligned NMU | scale, raw product absolute error |
| A8 | crossed − aligned NAU | scale, raw decrement absolute error |
| A9 | degree-only − crossed NAU | scale, raw decrement absolute error |

Within the layout panel resample whole mathematical groups separately
within each family. Composition has one stratum. For arithmetic draw
unsigned a levels and unsigned n levels independently with replacement.
Retain all signs and both fixed nuisance magnitudes within each cell.
Draw paired seeds independently of the groups. Use NumPy's default RNG
with seed 430781. A single withheld tree family and four unsigned degree
levels limit the interpretation of these intervals.


## B · What does physical structure buy at matched budgets?

[Design](https://github.com/calebaiken/Black-Star/commit/a74a97972cf7978e9382d456156409af1fa9475e)
· [Configuration](configs/composition_physics.json)
· [Catalogues, target hashes and verification](results/composition/physics/design/index.json)
· [Control integrators](blackstar/composition/physics_reference.py)

### Population and common exposure

Use fresh dimensionless canonical states, no sources or boundary forces.
For smoke use seed 499, four updates and six output steps. Pilot seeds
401–403 and confirmation seeds 411–415 train on disjoint stage catalogues.
Each full fit uses FP64 after default PyTorch initialization, 300 updates
at 0.004, validation every 30, 4,800 presentations and 15 full passes.
Clocks have 80 training amplitudes, four quarter-turn views each, and
eight validation amplitudes. Graphs have 320 training and 16 validation
configurations. All methods within a system share the same frozen batches.
There are 26 fits per seed.

Across roles and stages exclude the previous 386 clock amplitudes,
multiples of 0.05 and every repeated amplitude. Separately exclude all
1,448 historical particle shapes and every repeated sorted multiset of
integer squared distances, ignoring labels, velocities, masses and edges.
Congruent or relabeled configurations collide under this key. Unrelated
shapes may also be excluded. The test covers the selected initial
conditions. It cannot preclude later intersections of trajectories.

Freeze all inputs, labels and solution arrays before training. Check
DOP853 at (rtol,atol) of (10⁻¹²,10⁻¹⁴) and (10⁻¹⁰,10⁻¹²). Limit maximum
coordinate changes to 10⁻⁷. Use independent Jacobi elliptic and complex
rotation solutions for the clocks, checked to the same limit. For graphs
assemble an incidence matrix over unordered pairs and integrate with the
tighter tolerance. Check initial forces against the directed vectorized law.
Group independent trajectories on one adaptive mesh per block. Record
vectorized field calls and paths per call. Use known-law step and half-step
controls, plus direct exact rotation for the harmonic cases. No predictor
receives a reference path, test label, test split or accuracy.

### Confinement and waveform error

The target is `H=p²/2+q²/2+q⁴/4`. Training and ID amplitudes are in
[0.4,1], larger amplitudes in [1.6,2.1]. There are 16 independent
amplitudes per test panel in the pilot and 24 in confirmation, each with
four dependent phases. Use 192 steps of h=0.1. Use the same
`SymplecticStep` interface and unit mass for all [potential maps](blackstar/composition/potentials.py).

| Family | V(q) | Trainable parameters |
| --- | --- | ---: |
| bounded | Previous two-layer tanh scalar R, width 24, no output bias | 672 |
| augmented | R plus learned multiples of tanh(q) and tanh²(q) | 674 |
| tail | R plus supplied true asymptotic term q⁴/4 | 672 |
| polynomial | a q²/2 + b q⁴/4 | 2 |
| hybrid | R plus the same learned polynomial | 674 |

For each learned coefficient use softplus of a trainable scalar plus
0.02. The two scalar inputs start at zero. R starts identically in the
four arms using it. These choices supply a polynomial basis and a positive
quartic lower bound where applicable. Continuous confinement follows
from compact sublevels, with the assumptions and derivation in the
architecture notes. A discrete step can violate the bound. Finite
rollouts alone cannot certify confinement.

Cross each family with MSE on the initial force or on all four state
coordinates over two autoregressive steps. Compare at 300 updates and
at **4,800 training force evaluations summed over examples**, counting one call per start for force loss and four for
two steps (300 versus 75 updates). This count excludes validation and
reference generation. It does not equate supervision or backward cost.
Both fits see the same initial weights. All learned test maps use two
force calls per trajectory per step.

Record mean true and learned energy drift, peak absolute position,
finite excursion rate (any |q| > 3), and departure from the estimated
continuous envelope where available. Report the upper tail of true
energy drift. Separately, for each bounded force and rollout fit, attempt
one [existing sufficient escape test](blackstar/geometry/confinement.py)
on the larger-scale path having greatest peak |q| at final weights.
Break ties by first catalogue position. Include all failures to certify.
Cross-check these selected learned fields independently by integration
and refinement. These are selected witnesses and cannot estimate the
prevalence of **continuous** escape.

### Harmonic frequency

Use supplied normalized canonical coordinates (Q,P), action
`I=(Q²+P²)/2`, and true `H=√k I`. The visible context k is positive.
The unit clock fixes k=1. The variable clock trains at k in
{0.64,0.81,1.21,1.44}. Its frequency panel holds out k in
{1.69,1.96,2.25,2.56} at training amplitudes. The joint panel combines
new k and larger amplitudes. ID and scale panels, phase views and
horizons are as for Duffing, using different groups. No model sees
√k as a predictor feature.

All six [models](blackstar/composition/frequency.py) start with the same
two-input width-24 tanh scalar f. Each receives one network evaluation
per start per update. The energy arm regresses H=I f(I,k) on true energy.
The derivative arm regresses ∂H/∂I on true frequency. Both use the
derivative as angular speed. The frequency arm regresses f directly
on frequency. The context control zeros the I feature before direct
regression, supplying independence of amplitude. The short and multi
arms use ∂H/∂I and mean squared unit chord at steps {1} and {1,4,16,32}.
These use supplied rotations at the predicted rate and different numbers
of target states. A one-coefficient least-squares H=cI fit supplies the
linear form. Direct frequency models report no explicit learned energy.

Rotate each step by the model speed times h. Measure absolute initial
rate error in radians per time **directly**, separate from frequency
estimated by trajectory winding. Also measure signed bias, true and
available learned energy drift, circular and unwrapped phase errors.
An exactly stationary predictor is a negative control for the inference
that energy preservation establishes frequency accuracy.

### Weighted graph interactions

All four [models](blackstar/composition/interactions.py) have exactly
1,010 parameters. MessageGraph sees Cartesian positions and the scalar
α. The other models share scalar networks over distance squared divided
by four, α and two neighborhood summaries. Use directed coefficients,
symmetrized coefficients, or the negative gradient of the complete
invariant potential. Share the same initial tensors for these three heads.
All models receive fixed edge weights and initial force supervision.
The supplied canonical kick–drift–kick integrator uses the measured
unequal masses through p/m. Use 80 steps of 0.04. Count one vector-valued
force per configuration in training and two per step during rollout.
Differentiating the energy includes derivatives through the summaries.

For s=|qⱼ−qᵢ|² and edge weight wᵢⱼ, the new training family is
`Fᵢ=Σⱼ wᵢⱼ (0.2+0.8(1+s)^(−α))(qⱼ−qᵢ)`. Train on α=0.5 and 1, three
to six particles, paths and cycles. Weights range from 0.5 to 1.4,
masses from 0.65 to 1.5 and initial momentum components from −0.3 to 0.3.
ID RMS pair separations lie in [0.55,1], scale in [1.7,2.4].

* Use ID, scale, new sizes (7 and 8), new topology (stars with 4–6 nodes)
  and a held-out law parameter α=1.5. Use eight configurations per n
  in pilot and twelve in confirmation, doubled per n for new sizes.
* For the separate **shape** challenge replace the algebraic factor by
  exp(−α s) at the usual α values. Also integrate the algebraic law from
  the identical observable state. This pair is one observation. There is
  no input identifying which of the two kernels generated the labels.
  Report both errors and half their reference-to-reference RMS separation
  as a lower bound on the average RMSE of any single prediction.
* Use separate symmetry groups, three or four per size for pilot or
  confirmation. Change both edge endpoints, momenta, masses and positions
  under the existing translation, reflection, rotation, permutation and
  combined fixtures. Evaluate normalized and absolute force and map defects.
  Include all nodes and all trials. Only symmetric central forces and
  invariant potential gradients carry the isolated momentum guarantees.
  Symmetry of the force Jacobian requires an additional check.

### Endpoints, timing and contrasts

Use the [existing per-path metrics](blackstar/geometry/measure.py). State
RMSE averages over coordinates and all future times. State NRMSE divides
each path's RMSE by the corresponding reference RMS floored at 10⁻¹².
Record first-step and full-horizon errors. Record mean absolute change
from initial true and available learned energy, and, for graphs, total
momentum (Euclidean norm) and planar angular momentum. Apply the canonical
symplectic Jacobian and momentum reversal screens to the first step.
Use the FP64 10⁻¹⁰ fixture limit on guaranteed, well-conditioned maps.
Use the earlier geometric phase convention arg(q−ip), squared unit chord,
cumulative principal increments, radius cutoff 10⁻⁶ and π/2 increment
screen. Use null and coverage for unresolved winding. Duffing winding
is a finite-time geometric diagnostic. Do not infer a global frequency
from it. Any unresolved primary trajectory precludes support.

The following confirmation differences use the first method minus the
second. Smaller is better. Except B4 use all 300 updates. The metric
is state NRMSE unless specified. Unit and variable refer to the two
different harmonic panels.

| ID | Difference | Holdout and endpoint |
| --- | --- | --- |
| B1 | force tail − force bounded | Duffing scale |
| B2 | force hybrid − force augmented | Duffing scale |
| B3 | force polynomial − force hybrid | Duffing scale |
| B4 | rollout hybrid − force hybrid | Duffing scale at equal force calls |
| B5 | derivative − energy | unit scale, absolute direct rate error |
| B6 | multi − short | unit scale, circular MSE |
| B7 | frequency − derivative | variable frequency, absolute direct rate error |
| B8 | context − frequency | variable joint, absolute direct rate error |
| B9 | potential − message | held-out interaction exponent |
| B10 | symmetric − directed | graph scale |
| B11 | potential − symmetric | stars |

Use the common paired analysis with seed 581643. Average four views per
amplitude. Stratify clocks by k and particle groups by n, topology and α.
Treat these systems as fixed. No seed or law pooling across experiments.
As a secondary sensitivity, estimate a CPU prefix for every model.
Within a physical system let B be the least median pilot update CPU time
over 300 steps. Save `round(300 B / median)` clamped to [1,300] on each
confirmation fit. Compare primary endpoints at these prefixes and report
actual training CPU, steps, force or rate calls, exposure and parameter
counts. These estimates do not match CPU exactly, especially when a
two-parameter model sets the budget. Other metrics and splits are secondary.


## C · Round-manifold integration

[Configuration](configs/composition_manifold.json) ·
[Design](results/composition/manifold/design/index.json) ·
[Scorer](blackstar/composition/manifold.py)

This deterministic control study has no training, weights, architecture
selection or update budgets. Register the starts, references and comparisons
before the first pilot score. Use dimensionless embedded state (x,v) for a
free unit-mass particle, in two ambient dimensions on S¹ and three on S².
Draw R uniformly from [0.6,2.4] and |ω| from [0.65,1.4], with either
direction, on a random orthonormal pair. The orbit key excludes repeated
radii even across dimensions and stages to ten decimal places. No oriented
copy of an orbit is an additional observation. Use independent draws
501–503 for pilot, 511–515 for confirmation. Each draw gives four starts
per dimension. Smoke seed 599 has one each and a shorter horizon.

Freeze a complex analytic solution for x and v at all 65 times, using
the initial speed divided by R. Compare to DOP853 applied to the
ambient geodesic equation with two tolerances. The maximum change and
the discrepancy from the analytic reference must each be ≤10⁻⁹. During
reference generation, before any comparison, [the first pilot case](results/composition/manifold/refinement.json)
exceeded this limit on refinement (1.24424×10⁻⁹). We tightened the
relative tolerances from 10⁻¹² and 10⁻¹⁰ to 10⁻¹³ and 10⁻¹² with absolute
tolerances 1/100 as large. The case, group key and limit stayed fixed.

Propagate to T=3 with 16, 32 and 64 equal steps. All arms receive
identical (R,x,v), no future states. No integration of a learned force
is involved. Compare five supplied algorithms.

* Ambient linear drift, holding v fixed, no manifold information.
* Normalize x+h v onto the sphere, then project the old velocity into
  the new tangent space.
* As above, then rescale to the initial speed. This supplies the
  conservation law in addition to the manifold.
* Intrinsic constant-speed exponential and velocity transport.
* RK4 applied to the local metric equations. Before each step, choose
  a regular patch away from the seam. Pull back velocity through the
  embedding Jacobian, integrate locally, then lift the result. Retain
  failures instead of projecting an invalid chart state.

The two primary contrasts use 32 steps and state NRMSE, the ratio of
concatenated future (x,v) error norm to reference norm, per path.
C1 predicts lower error for intrinsic than project. C2 predicts lower
error for speed than project. A strict decrease with full coverage meets
the direction. Average paired differences within each seed over both
dimensions, then across seeds. Unlike trained models, the seed indexes
a complete block of initial conditions. Enumerate all ordered bootstrap
draws of the independent seed blocks for the 2.5% and 97.5% percentiles.
Keep methods and resolutions paired. The blocks describe numerical
variation across starts, with no training variation. Other comparisons
are diagnostic. Require maximum intrinsic path NRMSE ≤10⁻¹⁰. Record
first-step and rollout RMSE, maximum fractional radius error, maximum
|x·v|/R², mean absolute kinetic energy drift, speed retention, final
great-circle distance on valid manifold outputs only, chart changes,
CPU time and peak memory. No geodesic distance is assigned to an
off-manifold point.


## D · Can a small ranker order supplied proof rules?

[Configuration](configs/composition_proof.json) · [Generator](blackstar/composition/proof_data.py)
· [Commitments](results/composition/proof/design/index.json) ·
[Deterministic search](blackstar/composition/derivations.py) ·
[Scoring](blackstar/composition/proof_score.py)

The goal is to expand products of sums and simplify literal subexpressions
of a dimensionless real polynomial. Repeated like terms can remain.
The answer is not unique. Only the original input goes to search.
A syntactic predicate checks the goal, and the independent rational
grader checks the completed result against the frozen source coefficients
**after** search. There is no equation solving, hidden answer input,
general theorem proving or claim of discovering an algebraic law.

Use an ordered, bounded depth-first traversal. At each node enumerate
the legal local actions in preorder. These are literal arithmetic,
neutral and absorbing identities, subtraction of identical expressions,
unfolding a square, and left or right distribution across a sum or
difference. An action includes its address. A candidate is a structural
option. Only an unvisited state proposed for admission incurs a
verification call. Each attempted edge must both match the rule at the
named address and receive a VERIFIED identity report with no outstanding
obligation from SENTINEL. Do not use the reference to guide the search.
Retain failed calls. Cap every search at **9 expanded nodes and 12 calls**.
The root counts when expanded, a solved leaf needs no expansion.
Exhaustion is inconclusive. Report calls and nodes actually consumed,
candidates enumerated, success and successful proof length. As secondary
outcomes report success within 4, 6 and 8 verification calls on the
same traversal. The public traces include the whole attempt log.

Compare four orderings. Break ties by first enumeration.

* Outer uses the original preorder.
* Inner tries greatest depth first.
* Compact chooses the smallest resulting tree and then greatest depth.
* Learned ranks the options with a shared 28→24→24→1 tanh network.
  It sees rule type, parent operator or root, the two child types, depth
  and two subtree sizes. No digits, variable names, path labels, output
  size, remaining distance, compact scores or target expressions enter
  the policy. This is imitation of the compact heuristic. The model
  cannot invent a rewrite.

Use eight training and two validation shapes shared across stages.
The initial decision alone is supervised. Use 320 training and 32
validation sources for each full stage. Every one has at least two
possible moves. Verify each development label with SENTINEL before
training. Keep only the frozen recommendation as the supervised class.
Use 300 FP32 updates of 16 choices, 15 passes, constant rate 0.004,
validation every 30 steps. Smoke uses 4 updates. Use paired searches
per learned seed (pilot 601–603, confirmation 611–615). Deterministic
baselines run once per source. The same baseline result is paired with
each seed without counting repeated baseline evaluations.

Exclude canonical polynomial matches across stages and roles, including
the 9,687 prior keys from A and its predecessors. Exclude shared
anonymized layouts and associative-commutative input shapes between
training, validation and the three separate evaluation catalogues.
No test layout matches the imported historical layouts. Draw coefficients
from 3–33 in development. Alternate this range with 38–68 in evaluation,
sample without replacement within a problem and randomly commute
sums and products. Change x to t in pilot and w in confirmation.
Each full stage has five fixed new structural families, 8 pilot or
12 confirmation cases per family. Subtrees and individual rules recur
by design. The numeric cases cannot establish coverage of new families.

D1, D2, D3 predict greater final verified success for learned versus
outer, inner and compact, respectively. Use the common strict direction
rule, counting every unsolved case as zero. Bootstrap training seeds and
complete sources within fixed families using seed 732615. Comparisons
are conditional on those five shapes. Keep the pilot and confirmation
separate. Test the policy on previously unvisited intermediate states
without additional supervision or adaptation.


## E · Follow-up on the failed shift decision

This study was designed **after** seeing A. Freeze the new comparison
separately before any pilot fitting. Its endpoint is role and operation
recognition, with no derivative rendering or solver. See [the new
generator](blackstar/composition/locality_data.py), [configuration](configs/composition_locality.json)
and [design](results/composition/locality/design/index.json).

Use real univariate inputs with exactly one power. If s=0 the expression
is `a h(v)^n + b`. If s=1 use `a (h(v)+b)^n`. When m=1 multiply the whole
result by j(v). For h and j choose v·v or v+v independently. Draw signed
four-digit a and b of distinct absolute magnitude from 1100–4499 and n
from 2–5. Train on (s,m) in {(0,0),(1,0),(0,1)}, giving 8 templates
including the inner and outer choices. Do not use (1,1) in development.
Train on 60 examples per template. Use 6 per template for validation.
Use x in development, z in evaluation. Tie the binary order of
coefficient and offset in training and reverse one in test. Additional
outer parentheses mark validation. Exclude every prior canonical input
or derivative key including D and every earlier test layout available
from the historical catalogues. Keep new keys unique across stages.
Hold designs fixed across seeds.

* The seen panel takes (0,1), and the combination panel takes (1,1)
  with the training choices of h,j. Each has four templates.
* Novel uses both (0,1) and (1,1), with h=v·v·v and both outer choices.
  This changes the very subtree that the localized classifier sees.
* Pilot has 12 examples per test template and confirmation 16. There
  are 48 or 64 per panel. No aliases or paired extra views.
* Use pilot seeds 701–703 and confirmation 711–715. Use 300 constant
  0.002 FP32 updates of 16 prompts with cross-entropy on all tags.
  Ten complete passes with shared shuffled batches, paired initial weights
  and the same 8,303 parameters and supervised tokens. Validation every
  30 steps. Smoke is separate with 4 updates.

Compare the A tree reader as-is (global), a readout centered on the
unique power with full messages and pool (focus), and a second readout
using only the unique power subtree (subtree). All receive exact parsed
trees. Focus relabels nodes and adjacency without changing edges. Subtree
supplies a hard structural restriction. The latter two reuse the same
weights for an additional pass dedicated to the shift decision. The
other logits always come from the full unmodified tree. During training
the shift gradients affect the shared weights. Compare matched labels,
parameters and updates. Report the extra pass and measured CPU cost.
The designs give different compute and information to the shift readout.

E1 and E2 predict higher shift and joint accuracy respectively for
subtree than global on combination. E3 predicts higher joint accuracy
for subtree than focus there. E4 predicts higher shift accuracy for
subtree than global on novel. Joint requires copied a,n,b,v and both
switches. Missing predictions count as errors for the missing fields
and for joint. The paired analysis uses seed 704293 and resamples
groups within each of the four fixed templates. A one-class combination
panel cannot identify an always-positive classifier. Inspect the seen
and balanced novel panels together with it. No claim extends to learning
how to locate the power or how to apply the calculus rule.


## F · Follow-up on graph failure at large distances

Register after B and before fitting on these new groups. Use the
[graph law and independent controls of B](blackstar/composition/physics_reference.py)
with fresh [orbits](blackstar/composition/restoring_data.py), [batches](results/composition/restoring/design/index.json)
and [configuration](configs/composition_restoring.json). Test a specific
mechanism, learned repulsion along long edges. This law is attractive
at every finite separation. No claim extends to general interactions.

The four trained arms have 1,010 parameters. MessageGraph and the
signed symmetric control are unchanged from B. Let u denote the mean
of the two directed scalar readouts **before** multiplying by the
positive edge weight. The other two symmetric models replace u by
u+0.6 or 0.01+softplus(b+λu). Choose b=log(expm1(0.59)) and
λ=1/(1−exp(−0.59)). This gives the same value and first derivative
at zero as the offset control. It does not equate the functions at
all starting logits. The positive head supplies a sign and lower
bound. The offset supplies a scale prior. Additionally, apply max(u,0)
to the trained signed model at inference. This clipping intervention
uses its exact loaded tensors, so it changes no fitting choices.
A zeroed edge can also weaken an attractive interaction. Neither
intervention guarantees a conservative field.

Draw three to six particles as in B. Use a new random path or cycle
per configuration and fixed positive edge weights. Exclude any match
to the earlier geometric or B groups and every internal match even
after uniform rescaling. Divide the sorted squared integer distances
by their greatest common divisor before comparing. This can exclude
unrelated shapes. Each stage has 320 development training and 16
validation configurations. Test ID, the earlier scale range, a
separate far range with RMS pair distances [3.4,4.8], and held-out
α=1.5 at ID scale. The far range dilates freshly drawn positions and
leaves the momenta and masses in the usual ranges. No original view
of these shapes enters another panel. Use 8 cases per particle count
in pilot and 12 in confirmation, plus separate symmetry fixtures.

Use the B graph training recipe (300 constant FP64 updates at 0.004,
batch 16, validation every 30). Use 801–803 and 811–815 for paired
pilot and confirmation. All architectures share starts, force labels,
rate, updates and training force calls. The three central models share
initial tensors. Freeze an approximate CPU prefix by the B rule within
these four fits. Report sensitivity at those prefixes. Reuse the
signed prefix for clipping. Every learned rollout has two force calls
per step for 80 steps of size 0.04. Count sign diagnostics on saved
states separately. The four-update smoke is separate.

All primary endpoints are last-step-model rollout state NRMSE. Lower
is better. Use the B paired stratification by n, topology and α with
bootstrap seed 840233. F1 compares positive minus offset on scale.
F2 compares clipped minus signed on scale. F3 compares positive minus
signed on far. F4 compares positive minus MessageGraph on scale. F5
compares positive minus signed on unseen α. Record mean errors,
dispersion, sign of initial and any later pair coefficients, whether
the total force virial ever exceeds 10⁻¹², growth of centered position
norm, momentum, torque, true energy, symplectic and transformation
diagnostics. Require normalized equivariance defects ≤10⁻¹⁰ on the
guaranteed maps. A negative pair coefficient, net outward force
virial and large rollout error are three distinct events.
