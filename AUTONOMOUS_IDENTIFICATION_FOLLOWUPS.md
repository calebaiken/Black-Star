# Mechanism checks after the first pilots

## Mathematical errors after the programs pilot

**Exploratory, same groups.** The three pilot fits made extra selections
on a subtraction whose left child was itself a constant expression.
They agreed on the two operand flags. This observation motivated the
following analysis, recorded after freezing all five confirmation
fits and before inspecting confirmation predictions or scores.

On the original zero-dose pointer, classify every site error by rule,
root versus descendant, operand dependence and whether the entire
inactive operand is a literal or a compound expression. Count
insertions and omissions separately. Compare the frequency of whole
program errors on product–chain groups with and without an outer
subtraction from a compound constant. Report denominators, the number
of independent tree groups and all five seeds. Count how often supplying
the correct expansion flags after inference would repair the failed
verified result. Report the other panels separately. Do not count the
same tree again for changes of literals, variable names or factor order.
These diagnostics cannot change the registered endpoints or the
original training grid. A further intervention needs fresh held-out
groups.
## A–B follow-up · Can a remote variable change the root decision?

**New prospective study, `reach`.** The first confirmation put local
readers near ceiling. Its remaining zero-dose address errors all arose
at a subtraction with a compound, variable-free left side. Correcting
the address alone repaired them. This motivates a transfer test where
the correct root decision changes and the inventory of symbols does
not. The original scores, including unsupported derivative checks,
remain fixed. No cases in this study are added to that denominator.

### Questions and commitments

* Can an explicit learned dependency state improve the decision at
  compound subtractions? Does it change end-to-end verified success?
* Does increasing the number of message-passing rounds actually teach
  the pointer to use distant information? More rounds make some decisions
  possible but cannot guarantee them.
* Can a purely syntactic consistency check on **predicted** bindings
  resolve errors without access to true labels? This is a supplied
  constraint, reported only as a diagnostic.

Give each test group two anchor expressions obtained by exchanging
one constant leaf in the left subtree with a variable leaf in the right
subtree. The right side always depends on the variable and contains the
held-out power/product motif. Only the second left subtree depends on
the variable. Keep identical operators, topology, leaf counts and literal
multisets. The root should go from inactive to active for expansion.
The **shallow** panel uses subtraction from a compound left expression.
The **distant** panel uses subtraction with both exchanged leaves exactly
seven edges from the root. The **sum** panel changes the enclosing
operation to addition. Use paired renamings and commutations. Never
count views, partners or redrawn numeric values as independent trees.
Reject previous canonical source/target, masked layout and AC shape
overlap, including the programs and search studies in this branch.

Train only on the strict source training cases of the corresponding
programs stage. These are declared development data. Use no earlier
evaluation cases as training or validation examples. Train from scratch
with fresh seeds and fresh paired batch permutations. All methods get
the same inputs and local labels. Use 300 updates, batch 16, constant
lr 0.002, one CPU thread, float32, final update, matched exposure
and the common fit-seal and replay rules. Retain all cells. Compare
the original local graph pointer at 6 and 10 rounds with a small
bottom-up network at the same two depths. Within architecture pair
initial weights. Also evaluate the supplied structural parser and
one consistency intervention per fit. The latter replaces the expansion
bit on binary sums, differences and products with the conjunction of
predicted child dependency bits. It cannot see whether a variable
actually occurs, and it leaves powers untouched.

### Architectural boundary and primary comparisons

At step zero a node state sees only its kind. With r local rounds,
the root state can depend only on kind labels at distance ≤r. This
follows by induction since messages traverse at most one edge per
round. A root-local classifier without global summaries or teacher
information must therefore return the same decision on the two
distant partners at six rounds. That limits mean root accuracy there
to 50% and strict pair accuracy to zero. The two answers may still
have different bindings or accidental derivative successes. Longer
receptive fields do not imply that information is learned or used.

The new reader learns an upward scalar dependency per occurrence.
The decision at round r uses the current kind, immediate child kinds
and aggregated predicted child dependencies from round r−1. Child
bindings read the corresponding child states at round r. Use the same
three supervised losses as the original pointer. No symbolic
dependency bit, selected site or rule label enters the input.
The upward direction and scalar channel are supplied architectural
choices. Both architectures use the existing exact syntax and
calculus executor.

Compare bottom-up 6 to pointer 6 on shallow pairs, pointer 10 to pointer
6 on distant pairs, bottom-up 10 to bottom-up 6 on distant pairs and
bottom-up 10 to pointer 10 on distant pairs. For each, predict higher
**both roots correct** and **both derivatives verified**, computed
per matched view, then averaged within each pair. Use the common
4,000-draw paired seed and whole-pair intervals. Report whole-program
pair accuracy, per-expression accuracy, over-selection, missed sites,
unresolved cases, consistency interventions and sum controls separately.
A better root decision alone does not establish compositional execution.
Keep the blind-spot checks exact and preserve failures, even if none
of the directional hypotheses is supported. Freeze generator, audit,
seeds, all samples and executable scoring before fitting.
## C · How much of the distinguishing force signal survived?

**Exploratory decomposition on the first outputs.** The clock basis
model's relative probe error barely changed with access to history.
Graph models improved rollout more consistently than force prediction.
The original absolute squared training loss, relative evaluation and
wide range of force scales could obscure useful distinctions between
twins. Re-examine the frozen force predictions without changing the
training or the registered metrics.

For every method with predicted probes, partition each original physical
group into its exact first-observation equivalence classes. Let P, F
denote predicted and true vectors on the common probes. Center each
within its class, writing P′, F′. Use equally weighted scalar components
and report

* within-class MSE E‖P′−F′‖², common-mode MSE E‖mean(P−F)‖² and total
  MSE. Check additive closure per class.
* relative skill `1 − E‖P′−F′‖² / E‖F′‖²`. A method always predicting
  identical forces for the twins scores zero. The target scores one.
  Also compute response gain `E(P′·F′)/E‖F′‖²`. A negative gain means
  opposite movement on average.
* For graphs split initially attractive pairs from initially repulsive
  pairs. Compare absolute force RMSE and relative force error. Keep
  both pairs in their common original group in pooled results.

Aggregate by original physical group and seed. Include the first and
nine-frame sparse estimates, direct, initial-only, equivariant where
available, potential, basis and hybrid models. The privileged solver
is excluded because its probes are computed only in grading. Verify
the analytical ambiguity bound and the first-frame negative controls.
Treat any resulting hypotheses about model changes as new questions.
## C follow-up · Distinguishing weak repulsion from attraction

**New prospective study, `response`.** The exploratory twin decomposition
found a mean gain of +0.76 on attractive graph pairs and −0.98 on
repulsive ones for the learned basis arm. Their respective distinguishing
MSE scales were 0.268 and 0.0000343. Even a small absolute error can
overwhelm the latter. These are discovery observations in the sense
of forming a hypothesis for this experiment. No change to the old scores.

Keep the original nine-frame graph observation, supplied three-column
dictionary, batch and optimization budget. Use fresh graphs and all
new, paired seeds. Fit the following seven variants of the **same**
trainable weights, sharing initialization within seed.

* `basis` and `weighted` use the original context and coefficient head.
  The first minimizes MSE. The second multiplies squared residuals per
  episode by (0.1/d)², using d=max(0.01, |g₀|). Here g₀ is the initial
  virial estimate from observed positions, edge weights and net forces.
  There is no tuning of weights on future forces or test labels.
* `scaled` and `relative` divide the virial channels by d and multiply
  the coefficient output by d. The loss is respectively ordinary and
  weighted. This 2×2 comparison tests the loss and representation
  separately. The current generator uses dimensionless quantities.
* `anchor` also projects the relative output onto the observed constraint
  a+b s₀+c/(1+s₀)=g₀, where s₀ is initial mean squared link length.
  This is a Euclidean projection in the specified coefficient coordinates.
  Valid for equal-length, noiseless initial links in the library. Test
  separately where the constraint can inject error. `snapshot` applies
  the same operation after repeating only the first observation.
* `trend` adds a supplied observable response statistic to `anchor`.
  Replace the always-zero initial virial-difference channel by
  s₀⟨Z,F−g₀B₀⟩/[d(⟨Z,Z⟩+10⁻⁸)] over the observation window, with
  Z=B₁−s₀B₀. B₀ and B₁ are net forces from the unit constant and unit
  squared-length columns at each observed state. This is a regularized
  linear slope estimate, exact in the zero-ridge, full-rank affine
  case. It supplies part of identification. It is neither a class label
  nor an independent discovery. All models still learn coefficient
  predictions solely from force labels. Include the one- and nine-frame
  sparse observers and privileged known-law control unchanged.

Use the previous in-family, large-scale, star, Gaussian and noisy graph
generators with independent draws. Block shape and coefficient reuse.
Group both signs together for full-population results and score each sign
separately within the same independent graph groups. Require the
first-frame control to have zero distinguishing skill. On the clean
in-family **repulsive** pairs, test `weighted` against `basis`, `relative`
against `weighted`, `anchor` against `relative` and `trend` against `anchor`.
For each expect lower force NRMSE and **higher within-pair skill** as
defined above. Both intervals must favor the method for a directional
claim of improved conditional prediction on this subset. Improved
relative error alone may be correction of a shared offset. A positive
gain alone need not imply positive skill.

Show the other comparisons, attractive and pooled results, ablations on
scale, shifted topology, unseen family and noisy observations, trajectory
errors and mechanical diagnostics even where unfavorable. In particular,
report tradeoffs on attraction, degradation with noise, coefficient
estimation and ranking against the sparse control. Do not present a
within-sign effect as a general improvement. Same fixed 4,000 crossed
paired resamples of seeds and original graphs as C. Use no held-out
scores for selection. Freeze the full generator, banks, scoring, seeds
and panels before fitting.
## D · Does state error reward attenuation?

**Pilot-informed mechanism analysis, same trajectories.** The joint
shift pilot has circular errors close to 2 at long horizon and final
amplitude ratios far below one. Reconstruction training lowered the
point estimate of NRMSE while reducing amplitude still further.
Register this decomposition before inspecting the confirmation
scores. It cannot change the original benefit criterion.

On unforced trajectories write f for predicted and y for true two-vectors.
Compute relative squared error as 1 + P − 2C, with
P=Σ‖f‖²/Σ‖y‖² and C=Σf·y/Σ‖y‖². One is a zero prediction reference.
Also split into radial error Σ(‖f‖−‖y‖)²/Σ‖y‖² and angular contribution
2Σ(‖f‖‖y‖−f·y)/Σ‖y‖². Require both identities to close. As an
**offline intervention** restore each prediction to the radius of the
observed initial state, preserving direction. Report unresolved cases
below 10⁻¹⁰ separately and use the zero estimate there. The constant
radius is a supplied invariant. This cannot fix phase. Repeat with
uniform attenuation of the original prediction by 0.5. No fitted
scaling. Use intervals 1–8, 9–32, 33–96, 97–192 and 1–192. Retain
paired contrasts on the joint shift for matched, shuffled, observable,
reconstruct, propagate, extended and rotation versus base, and matched
versus shuffled and observable. Report all arms and unforced panels.
Use the original four stiffness strata, group and seed bootstrap.
Do not count this calculation as fresh independent evidence.
## E · Does projection supply most of the prediction?

**Exploratory after the first scores.** Projecting the ambient-network
predictions gave lower overlap error than either chart metric family.
On a round sphere a free trajectory has zero *tangential* acceleration.
Projection alone might do much of the work. On both original stages
and both speed ranges compare projected deployment with an exactly
zero ambient acceleration under the very same position and tangent
projection. Also rescale the latter velocity to its measured initial
speed after each projection. This supplies an additional invariant.
Use 16 steps, then 32 and 64 for these two deterministic controls,
scoring only on the same original time grid. Include unprojected
constant velocity at the original budget. Reproduce each zero-field
result independently by a scalar angle and speed recurrence, checking
one tensor implementation against the formulas below. Do not double
count charts. Use the original signed paired contrasts and intervals
for state NRMSE of the learned projection against each control on
each speed range. This addition cannot change the registered table.

If speed is v, tangent step length hv gives a turn through
atan(hv/R). Projection of the original velocity onto the new
tangent therefore reduces speed to v/√(1+(hv/R)²). Iteration gives
1/vₙ² = 1/v₀²+n(h/R)². Rescaling instead keeps the same angle
at every step. The first update introduces O(h²) speed error per
step and the latter O(h³) angular error. Check the respective first
and second order global trends. These geometric projections are
supplied constructions, not learned geodesic equations.
## Locked designs for reach and response

* [Reach configuration](configs/autonomy_reach.json) and [manifest](results/autonomy/reach/design/index.json)
  bind 16 pilot and 48 confirmation pairs per panel, each with original,
  renamed and commuted views. Including the two smoke pairs per panel
  there are 396 new masked tree shapes and 792 new input and derivative
  coefficient maps. The paired 6/10 round networks use widths 32
  (tree pointer) and 54 (scalar-message MLPs). Use pilot seeds
  1801–1803 and confirmation 1811–1815.
* [Response configuration](configs/autonomy_response.json) and
  [manifest](results/autonomy/response/design/index.json) bind 12 pilot
  and 32 confirmation graph groups per panel. Including smoke and
  development there are 506 layouts, four coefficient tuples each,
  after blocking 4,954 historical normalized shapes and all 1,704
  graph laws from the first identification study. The force network
  retains its original 32 hidden units and 12-channel context, 300
  steps of 16, lr 0.003 and double precision. Use pilot seeds
  1901–1903 and confirmation 1911–1915.

The two studies reuse no fitted models. Their measurement code and
independent audits are committed before scientific fitting. Each
confirmation receives its own decision record after full pilot review.
## F follow-up · Can a ranker navigate longer derivations?

**New prospective study, `routes`.** Both greedy and beam rankers tied
edit search at 100% in the first composite panel. A diagnostic on
twelve deeper problems (only three recurring deep components) gave
66.7% learned rank success against 25% greedy edit success. That
difference could be specific to search ordering, the small sample,
or a particular subproof. Test on fresh identities using two panels.

1. `recurring` repeats the three long local motifs with new surrounding
   contexts and co-occurring goals. This measures transfer to fresh
   compositions involving published motifs.
2. `different` uses eight additional long witness patterns, written
   independently of any scored output on the new problems. All use
   the same legal operators. The generator takes cases without
   consulting policy successes, mismatch, greedy costs or difficulty
   for any particular method. Block canonical equality groups and
   masked endpoint reuse across both panels and all earlier math
   studies. Keep distinct constants, contexts and domains together
   **within** each long motif for the primary analysis.

Use the original F development and validation problems only, no deep
training, new paired seeds and training banks, the same width, 300
updates, loss definitions, 12 expanded states and 16 SENTINEL calls.
Evaluate every prior search and a new deterministic heuristic based
on exact common subexpressions. Count unmatched subtrees including
multiplicity on both sides of a candidate and its goal. Prefer fewer,
breaking ties by the ordered edit heuristic, then by enumeration order.
Apply both greedy and width-two search. This uses the same supplied
features as the value MLP. No change to the rule library or permission
to accept an unchecked move.

Compare rank against edit and against subtree overlap, each in greedy
and width-two form on each panel. Predict higher verified success.
The eight primary intervals use crossed seed and **whole long motif**
resampling. This is deliberately conservative about pseudoreplication
from the same short catalog. Report grouped per-seed differences,
per-motif results, and secondary intervals resampling identities inside
fixed motif strata. Keep calls and proof lengths alongside success,
record rule and budget failures and replay every accepted derivation.
A gain on recurring motifs alone cannot support transfer to other
proof patterns. Three or eight motifs are too few for a broad claim.
## A–B · What did the correct answer hide?

**Post-confirmation diagnostic on reach.** The ten-round upward
reader verified both derivatives on all the distant pairs. It only
matched both reference plans on 87.1%. Recheck every program on both
stages. Count errors at roots and proper descendants. Distinguish
differences between a constant-stop instruction and another rule
with inactive operands, redundant differentiation of an inactive
subtree, and omitted active work. Count sites and expressions
separately. Test whether changes of rule on syntactically constant
subtrees with no active edge can affect the derivative. Keep every
original score. Never relabel a noncanonical program as a correct
structural prediction because of the final answer.
### Routes locked design

[Settings](configs/autonomy_routes.json) and [manifest](results/autonomy/routes/design/index.json)
bind 28 pilot and 84 confirmation problems. Use four and twelve cases
per recurring motif respectively, and two and six per different motif.
There are 123 identities including smoke, with 246 distinct masked
endpoint shapes and 950 verified witness transformations. Witness
lengths are six to eleven moves. They are upper bounds. Use seeds
2001–2003 and 2011–2015. Keep all five scores for each problem.
The deterministic overlap cost is 128 times the unmatched subtree
count plus ordered mismatch. This orders counts lexicographically
since the trees contain at most 31 nodes apiece. No scale fitting.
## A–B · How far do the learned messages generalize?

**Post-fit mathematical diagnostic on the fixed upward networks.**
The empirical reach result is near ceiling for correct derivatives.
Its failures on exact plans concern inactive subtrees. Test a stronger
conditional claim about the *real-arithmetic interpretation* of the
stored weights. This is a bounded network check independent of held-out
performance. No refit, selected seed, changed official score or
population extrapolation.

Consider well-typed expression occurrence trees over constants and one
variable, with +, −, × and a positive integer power whose second operand
is a number leaf. Check (i) unrestricted bases and (ii) the subclass
in which every power base syntactically depends on the variable. Include
arbitrary inactive compound terms. Ignore bounds on sizes for the
induction, making the claim stronger. Require tree height in **edges**
at most the number of trained rounds. Treat tree construction, the rule
table and exact sparse arithmetic as supplied. Exclude lexical parsing,
overflow, rendering, chart/domain extension and SENTINEL resource limits
from the property.

Use interval induction over kind and syntactic dependence for the
upward scalar signal. Include every child pair, even pairs not seen
in training. A bound on the sum suffices for each nonlinear map
given the kinds. Check the signs of the dependency and expansion
logits, then compare the lower bound of the prescribed rule with
all other upper bounds. Separately allow either stop or the typed
operator on a constant subtree with correct inactive flags. Report
the deepest proved prefix per condition, together with unresolved
local contexts. Use exact integer affine bounds, outward rounding,
monotone nonlinearities and deterministic subdivision where needed.
Save the results for every six- and ten-round pilot and confirmation
network. Intervals that cross a decision boundary are inconclusive.
A *counterexample* requires a concrete tree and an independent check.
Exercise small analytic trees and the known real task through the
ordinary FP32 pathway for comparison. No formal guarantee about a
BLAS kernel, rounding at deployment, the public parser or correctness
of unrelated functions follows from this test.
## F · Does the node ceiling restrict width-two depth?

**Exploratory after routes.** A width-two search expanding two parents
at every level after the root needs 1+2(d−1) expansions to fully
process the parents of depth d. With 12 nodes it cannot finish the
seventh layer of transitions at that occupancy. Many planted paths
have eight to eleven moves. A shorter solution may exist and sparse
frontiers can go deeper. Check the realized effect without changing
the original budgets or any policy.

On the closed routes models and the same two panels repeat greedy and
beam rank, value, edit and subtree overlap with *equal larger ceilings*
of 23 expansions and 24 verification calls. This allows twelve
full-width transitions in the absence of rejected edges. Verify
before traversing, grade only after storing prediction hashes,
preserve the new proofs and replay them separately. Compare success
and actual cost for each policy against its own 12/16 result, and
beam against greedy under the new budget. Group by long motif.
Report losses as well as recoveries. Completing a partially expanded
layer can change the preferred branch. A budget sensitivity on these
groups cannot establish general superiority.

## C · When is a single family defensible?

**Exploratory after response.** Close predictions from the trend head
rarely had exactly the sparse support of the generating law. The
first nine-frame sparse estimator withheld exact identification under
noise. Analyze the distinction between compatibility and uniqueness
using a conservative set of graph supports. No changes to individual
estimates. Use only already released graph observations from `laws`
and `response`. No classifier tuning on the test groups.

Supply the known independent Gaussian force noise level (0.01 on the
noise panel, zero otherwise) and the same central-force library. Treat
states and graph as exact covariates. For this check give each family
only **sign constraints**, allowing its closure. Include positive and
negative constants, positive affine slope with nonpositive intercept,
and a negative screened coefficient. Use no amplitude range, true
law label or coefficient. At 1, 2, 4, 9 frames return every family that
could fit within a simultaneous confidence region for the unknown
mean forces. An empty set rejects the library. A multiple-family set
abstains. Report singleton, wrong singleton, inclusion of the generating
family, empty and multi-family fractions. An unseen Gaussian law has
no true class in this library. Report compatibility and misleading
singletons there separately.

For m scalar measurements project onto the three columns of a reduced
QR frame of the dictionary (complete to three columns even at rank
deficiency), and its orthogonal complement. Require squared residuals
within the separate 97.5% chi-squared thresholds with 3 and m−3
degrees of freedom under known noise. This gives at least 95% coverage
**for the true in-library mean per episode and prefix**, conditional
on the design, by a union bound. It is not a probability assigned
to any individual law. Report numerical rank separately. In the
noiseless limit require a force RMS residual ≤10⁻⁸. Use exact-data
rank deficiency and support overlap as negative controls. The
averages use whole groups with both signs. These checks do not use
the timing of later states to estimate the acceleration independently.
## A–B · Independent review of the bounded decision claim

**Secondary verification, same weights.** The real-arithmetic interval
test for all 16 upward fits proved the sufficient execution property
through their registered radii. Check this result using a second
calculation. Use the final child-message intervals only as *candidate*
sets. Expand each side by 0.00005, include every ordered child pair,
and check closure under the learned update, including both leaves.
Require expansion and operand decisions with strict sign margins and
a strict gap separating allowed rules from all disallowed ones.
Check a single common partition into 16 subintervals per input sum.

Use directed decimal arithmetic. Bound the exponential independently
by powers of 1 ± x/n, with n=2⁴², using repeated squaring rather than
the exponential function. Check first with no perturbation then with
arbitrary absolute offsets up to 10⁻⁶ on each affine result, each
tanh or sigmoid, and the incoming scalar sum. Keep kind counts exact.
This is a conditional robustness model, not a bound on an actual
CPU kernel. A failed enclosure is inconclusive even if all sampled
answers are correct. No promise about inputs beyond the available
message rounds. Retain both outcomes on every fit.
## A–B · Does a learned recurrence work beyond its trained radius?

**Prospective held-out inference experiment, `height`.** Both interval
calculations on the fixed upward fits found sufficient execution margins
for complete subtrees. The second check established closure of the
candidate regions under one further update of any legal kind. This
motivates a structural extrapolation test using the original last
checkpoints and no additional supervision. The new inputs are held
out. The seeds and weights are exactly those in `reach`, hence this
is no additional training replication.

Create two equal-topology terms with opposite root expansion decisions
by exchanging one constant and one variable at distances **11, 12 or
13**. Use each of addition, subtraction and multiplication at the root,
with a product and a power of a compound base in the right child.
The left spine is initially constant. Include a fixed outer division by
the independent variable on half the groups, with the nonzero domain
retained. Count depth in edges inside the numerator, since the outer
quotient is supplied separately. Reserve two pilot and five confirmation
pairs per depth × root kind × domain stratum. Keep the two partners and
their original, renamed and commuted views together. Reject historical
functions, derivatives, masked layouts, AC shapes and previous study
groups. Generate without model predictions or verifier success filters.
The trees may exceed the earlier 64-token prompt budget. Use a graph
compiler directly on the bounded AXIOM input, with identical channels
on overlaps. No Small decoder comparison at the extended text length.

For **all** upward and pointer models from the six- and ten-round
training runs, compare their original prediction with fourteen
synchronous rounds using the same weights. Also evaluate a single
bottom-up sweep of the same upward network. Compute each node's scalar
from final child scalars once in increasing order of height. Evaluate
the local decision from the two child kinds and their scalar sum,
binding each edge by the child's final logit. This traversal supplies
syntax and scheduling only. It has no dependency test, teacher
locations or calculus labels. In exact arithmetic a node of height
h stabilizes after its dependency has been evaluated h+1 times.
The fourteen-round and scheduled programs should agree, including
any redundant operations on constants. Check actual FP32 decisions
and report mismatches. Include the deterministic structural control.
Use the unchanged typed executor, independent coefficient comparison
and SENTINEL derivative check. Count failures and unsupported cases
on the full sample. A small step evaluation count is not a guarantee
of faster implementation.

The **four primary effects** compare the scheduled ten-round-trained
upward weights with (i) the same weights at their original radius and
(ii) the ten-round-trained conventional pointer expanded to fourteen
rounds. Expect higher **both roots correct** and **both verified**
fractions on the pooled balanced panel, using 4,000 crossed paired
resamples of the original seeds and whole pairs within the 18 strata.
Use the earlier support criterion. The first comparison has an exact
root blind spot by construction. The second gives both methods access
to the whole tree. Neither matches compute. Record local evaluation
counts, inference times, per-depth, domain, exact-plan, equivalence and
failure diagnostics, including the six-round and supplied controls.
A certificate conditional on real computation and bounded errors does
not cover the numerical implementation or guarantee acceptance by a
resource-bounded verifier.

Freeze the generator, ordered data commitments, original tensor
identities, graph compiler, schedules and scorer before pilot inference.
Bind the complete grid to the pilot before confirmation, without
dropping settings. Reproduce from the independent installation's
training replay. Archive first outputs as digests and grouped records.
### Height locked design

[Configuration](configs/autonomy_height.json),
[committed groups and weights](results/autonomy/height/design/index.json)
and [reference checks](results/autonomy/height/groups.json) cover 126
pairs in disjoint partitions, 252 source and target pairs, 504 masked
layouts, and 756 expressions including aliases. The inference grid
has 31 pilot and 51 confirmation jobs. A synchronous dependency row
is one application to a single node, including padding. The original
implementation applies the scalar network once more for its final
edge flags after fourteen rounds. Compare those actual rows with the
occurrence count, in addition to recording job CPU time. Use all original
last weights. No new fits are credited to this study.
