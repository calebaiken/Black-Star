# Autonomous structure and scientific identification · prospective protocol

Parent `research/jepa-auxiliary` at `d01a37864dbb06544a4bf2aa1a34216db16a0263`.
Black Star 0.5.0. This is a sequence of prospective registrations. A track must
have its own dated-in-Git design, executable scorer, dataset commitments and
fit grid **before** its pilot. Later tracks may use engineering experience from
earlier ones. They must use new groups for new claims. PRs #1–7 remain public
regression fixtures. JEPA stays off by default.

## Common contract

1. Generate all stages in one deterministic pass. Publish the configuration
   and canonical SHA-256 digests of the development, bank, inference and
   separate reference records. Keep the large regenerable files local.
   The smoke cells test paths only. No decisions use smoke scores. Validation
   monitors training. Use the final fixed step even if validation peaks early.
2. Use a separate pilot and five fresh confirmation seeds, with paired data,
   row orders and optimization schedules within contrasts except where the
   intervention explicitly changes them. Order fits by a fixed seed-dependent
   shuffle. Record initial tensors, all updates, counts of scalar or token
   labels, RNG, optimizer and checkpoint hashes. Exercise interrupted
   training at 57% of steps for each first-seed condition.
3. Seal **all** weights and training summaries for a stage before releasing
   inference inputs. Commit the seal before first scientific inference.
   Inference receives model inputs and allowed development information only.
   Give the grader the reference file after publishing every raw prediction
   hash. Keep every first result. Pilot effects cannot select seeds or remove
   controls. Freeze the exact confirmation schedule in a separate commit
   referencing the pilot. Scope changes require new prospective records.
4. Compute condition differences within each seed and physical/structural
   group. Average dependent views first, then groups, then seeds. Reuse a
   fixed deterministic comparator across seeds. Show individual seeds,
   mean paired differences (named arm minus reference), seed SD and central
   95% percentile intervals from 4,000 crossed resamples of paired seeds and
   whole groups. Retain declared strata. Intervals describe sensitivity
   within the generator and chosen seeds. Small panels, shared generators
   and multiple comparisons limit population inference. Require a favorable
   interval excluding zero for directional support on a named endpoint.
   A direction on one metric cannot establish a broad benefit.
5. Use single-threaded CPU PyTorch, AdamW (default betas, weight decay 0.01),
   fixed rates, one batch per update and global norm clipping at 1 unless
   overridden. Check disk space before training and between fits (at least
   2 GiB free), peak process memory during training and between jobs
   (target under 2 GiB, stop at 3 GiB). Keep large arrays, logs,
   predictions and checkpoints in new ignored directories. Record process
   CPU times and high-water marks. Timing is descriptive. Repeat the
   experiments in a fresh installation and compare value digests separately
   from file bytes, elapsed time and independently derived controls.

## A–B · Programs for differentiation

**Question.** In a parsed polynomial, does learning which operations and
operands matter locally transfer to a never-trained combination of a product
and a nontrivial chain? Can a small number of distinct joint examples
replace a supplied location?

* Work in one real variable with a finite AXIOM grammar. Derivatives of
  constants and variables, arithmetic, and a fixed rule library are
  supplied to the modular systems. Learned outputs are decisions about
  where and how to use those rules. Direct answer generation gets text only.
  Use an explicitly restricted nonzero real domain for division by the
  independent variable. Report unsupported syntax separately.
* Reserve **all** products having two variable-dependent factors and at
  least one immediate power of a non-leaf variable-dependent base. Admit
  regular products and such powers separately in strict training.
  Include held-out individual operations in new structures as a control,
  multiple competing same-type nodes, a harder nested composition and a
  rational stress panel. Vary literals, association, order and variable.
  Test renamings and commutations as paired views only. Block anonymized
  associative/commutative tree keys and canonical input and derivative
  coefficient maps across splits. Exclude released polynomial groups.
* Keep the PR #6 recurrent tree encoder. Adapt its pooled route readout
  to multiple candidates. Compare a per-node supervised pointer, graph
  attention, iterative refinement and deterministic selection. Include
  supplied location and rule interventions. Supervise operator selection,
  operand edges and local rule choice on development only. Require the
  executable program to use the actual predictions. Report exact address
  sets, binding, rules and joint recognition, errors passed on to the
  derivative, response status, independent equivalence and SENTINEL
  verification. Score the full denominator including missing outputs.
* Primary zero-shot comparisons on the new product-chain panel are
  supervised pointer versus global, attention versus pointer, and iterative
  versus pointer on whole-program recognition and jointly verified
  derivative fraction (higher). Secondary diagnostic comparisons use
  gold locations, gold bindings or gold rules one at a time, and exact
  structure. Compare a Black Star Small answer-only decoder on verified
  success. There is no oracle rescue in a learned score.
* Train the pointer with 0, 1, 2, 5 and 10 distinct joint examples
  replacing regular examples at identical positions. Match the number of
  presentations per replaced example. The primary dose contrast is
  10 minus 0 on the same two endpoints. Preserve the entire curve,
  including nonmonotonicity. Call these distinct examples and disclose
  repeat counts. Keep novel test trees disjoint even at the highest dose.
* Order study is development only. Trigger only if the zero-dose pointer
  exceeds 10% whole-program accuracy on the pilot validation set averaged
  over pilot seeds. Compare shuffled interleaving, strict increasing
  complexity and replay by permuting the same complete batches, followed
  by a shared mixed practice block. Record validation performance just
  before and after practice by difficulty. No test-based schedule choices.
* A separate design record will fix numerical bounds, banks, seeds,
  objective weights, contrast table and endpoint definitions before fitting.
### A–B locked design

See [configuration](configs/autonomy_programs.json) and
[ordered commitments](results/autonomy/programs/design/index.json).
The anchors are unique Laurent maps. The denominator of the rational panel
is the variable itself, under a nonzero real assumption. All other panels
are real polynomials. Include separate renamings and full commutations as
sibling views. Aggregate all three views and every literal redraw of the
same masked associative/commutative tree before resampling. Use 32 such
trees in confirmation for the main comparison, 24 for individual
constituents, 20 for harder nesting and 16 for the quotient stress test.
These are generator-defined panels. A single "combo" problem may itself
have additional structure. Report eight fixed syntax/domain probes separately.

Every binary occurrence predicts an expansion bit, a rule (constant stop,
addition, subtraction, multiplication or power), and two bits binding
child derivatives. Expand products, sums and differences with two syntactically
dependent operands and powers with a non-leaf dependent base. Score exact
sets over **all** occurrences. The joint endpoint requires every decision
to agree. The verified endpoint requires both independent rational
coefficient equality and an affirmative SENTINEL derivative check.
Abstention, decoding failure and inconclusive checks earn zero. Gold
interventions replace selected axes only **after** the predictor returns.
The separate oracle model receives exact expansion markers in training
and inference. It uses the supplied addresses in its final plan.

Use the PR #6 tree width (32) and six shared rounds. Compare global
pooling with candidate kind, a shared local head, global attention after
the rounds, and feedback of tentative decisions and the pooled summary
after three rounds. Average sitewise selection BCE, rule cross-entropy
and mean child BCE equally. Use lr 0.002. Use answer-token cross-entropy
including EOS for the 2-layer width-64 Small comparator at its inherited
rate 0.0005515 and 64 generated tokens. Its supervision, parameter count
and compute differ from the graph fits. It has no supplied operation
library. No address, operand or rule is passed to an unprivileged encoder.

Use 300 updates of 16 examples and a shared bank with ten presentations
of each of 480 examples. Within the last ten rows of the chain block,
swap a powered compound term with a simple power between a product
and a sum for the first k rows. This preserves literal multiset, operator
inventory, label count and row frequency. It changes functions, answers,
local contexts and placement. The optimization seed varies, the chosen
k examples are fixed within stage. The 10-shot condition therefore
includes 100 presentations of the motif.

If triggered by final pilot validation, compare orders on **development**
in both stages (no held-out inference). Refit the interleaved pointer and
require matching weights. Preserve within-tier batch order and multiplicity.
Use local mixtures, products and chains as the three tiers. Strict uses
80 updates per block. Replay starts with 40 local updates, shuffles
20 local with 60 product, then shuffles 20 local, 20 product and 80 chain.
Interleaving shuffles all 240 tier labels. Apply the same interleaved last
60 batches. Inspect the validation curves and report whole-plan success
at 240 and 300, losses and recoveries of previously correct or wrong
examples and net change on each tier. These are diagnostic estimates
conditional on the gate. No order is selected for confirmation.
## C · Identifying a field from a short history

### Hypotheses and endpoints

Use synthetic, dimensionless episodes. At the first observation multiple
laws share **exactly** the same state and net force. Ask for a force
function on new common probe states, then advance the observed system
from the last measured state. A single snapshot cannot identify the law
for these twins. The primary sample unit is the entire set of twins.
Do not use forces, parameters or states from after the observation window
for inference. Keep the final integration start identical across methods.
Report the irreducible first-frame probe MSE from the within-twin
variance on the common probes, irrespective of each algorithm.

On new in-family episodes of each system, compare history versus
initial-only context for the learned basis, history versus initial-only
sparse identification, learned basis versus unconstrained history model,
and sparse history versus learned basis. Primary outcomes are normalized
probe-force RMSE and 12-unit (oscillator) or 4-unit (graph) clipped
rollout NRMSE, both lower. For graphs additionally compare the equivariant
and gradient models with unconstrained history. Directional hypotheses
favor history, structure and the small sparse library here. Unknown laws,
larger scales, topology changes, force noise, short prefixes, law recovery
and stability are diagnostics. Predict a negative control outcome of no
defensible identification from the shared initial snapshot. No inference
about discovery of the supplied library or uniqueness outside it.

### Systems and interventions

* Unit mass oscillator with conservative restoring force `−kq − bq³`,
  optional `−γv` or `d cos(1.75t)`. Include harmonic, hardening,
  metastable softening, damped and forced twins. Withhold a quintic
  term and a saturating attractive interaction. A negative quartic has
  no global lower bound. Check its initial energy against the barrier.
* Planar point masses with undirected weighted edges and time-independent
  central forces `wᵢⱼ g(s)(qⱼ−qᵢ)`, `s=‖qⱼ−qᵢ‖²`. Equal initial link
  lengths give the same force for attraction and a law with a repulsive
  core. Separate a second pair by making a weakly repulsive linear
  radial coefficient and a softened repulsion agree at that length.
  Vary graph shape, masses, topology and coupling. Withhold a Gaussian
  radial coefficient. Freeze context throughout each rollout.
* Supply states and measured forces at nine equally spaced times, including
  the shared start. Supervise neural fits **only** on forces at independent
  query states from training laws. No parameter or class labels. Compare
  neural history encoders with unconstrained readout, equivariant central
  readout (graphs), potential gradient, learned coefficients in a supplied
  library and bounded potential correction. Pair the basis head with a
  control repeating only the initial observation. Use the same pressure
  on force prediction, updates and case presentations throughout.
* Include classical regression on the supplied basis with explicit
  identifiability checks, 1/2/4/9 observation sensitivity and an oracle
  numerical integrator. Distinguish a conditional coefficient recovery
  from a predictive field fit. Score law-class projections separately
  from any scientific identification verdict. Require independent
  probe and trajectory agreement to support identification. Retain
  rejections, rank failures and attractive but incorrect conserved models.
* Freeze an independent adaptive IVP reference and verify tightening,
  a harmonic limit, force signs and symmetry. Report true energy drift
  or work balance, applicable momentum, phase and conditional symplectic
  defects, extrapolation and escape flags. Do not call a surviving finite
  integration a confinement proof. A separate commitment fixes parameter
  ranges, tolerances, steps, stencils and analysis before fitting.
### C locked design

See [configuration](configs/autonomy_laws.json) and
[adaptive checks](results/autonomy/laws/design/index.json). For clocks draw
q₀ in [0.64,1.15] ([1.28,1.58] at scale), v₀ in [−0.60,0.35] and k₀ in
[0.95,1.35]. Match initial force −k₀q₀ by adjusting the linear term.
Use b in [0.08,0.23] or [−0.14,−0.08], γ in [0.10,0.25], d in
[0.10,0.20]. The omitted laws add −cq⁵ with c in [0.025,0.06] or
use −Aq exp(−q²/2) alone. Nine observations at 0.125 spacing precede
240 RK4 steps of 0.05. Use geometric phase in (q,−v), winding only
where resolved. Measure true energy and model energy separately.
For open systems integrate work along the **predicted** path by the
composite trapezoid rule. Report conditional symplectic defects only for
conservative target systems.

Use five particles on paths and forks, six on the held-out star.
Masses lie in [0.85,1.75], edge weights in [0.6,1.15] and initial
link lengths in [0.85,1.12] or [1.32,1.56]. At initial squared length s₀
use pairs of coefficients g satisfying g(s₀)=k or g(s₀)=−r, for
k in [0.28,0.56], r in [0.018,0.046]. Positive twins use a constant
or a+b s with a in [−0.42,−0.12], negative twins a constant or
−r(1+s₀)/(1+s). Unseen laws multiply the initial value by
exp(−β(s−s₀)), β in {0.25,0.85}. Nine observations at 0.10 intervals
precede 100 kick-drift-kick steps of 0.04. Probe translations, rotations,
reflections and relabelings with every measured feature transformed.
On both systems the noise panel adds independent Gaussian measurement
noise σ=0.01 to forces, sharing the initial noise within identical sets.
Use centered canonical Jacobian differences with displacement 10⁻⁵ and
fixed observation context. A nonfinite state or component exceeding 64
stops that path. Assign rollout score 10. Otherwise use RMSE divided by
RMS of the reference over post-start states, capped at 10 for this
endpoint. Retain failures and conditional raw errors. The probe-force
denominator is the individual episode's true force RMS (floor 10⁻¹²).

Use per-system development sets of 480 episodes, 12 independent probe
states per episode, 300 updates of 16 episodes in binary64 at lr 0.003.
Every group shares probes across its laws. Pilot has eight groups per
panel, confirmation twenty. Use identical orders within system. A
width-32 encoder maps the measured history to twelve channels. The
initial-only basis model repeats its first observation nine times and
shares initialization with the full-history basis. Exact equations
enter solely as explicit basis features, the sparse comparator, the
privileged grading control and independent reference construction.

For sparse identification enumerate supports in
[identification.py](blackstar/autonomy/identification.py). Minimize force
RMS residual plus 10⁻¹⁰ per active column. Use SVD thresholds 10⁻⁸ relative
and 10⁻¹⁰ absolute. Require full dictionary rank, correct sign restrictions
and residual ≤10⁻⁸ for exact-data compatibility. Noise can prevent a
verdict. Corroboration additionally requires a known family, correct class,
maximum absolute coefficient error <10⁻⁶, relative probe error <10⁻⁶ and
rollout score <0.05. Report nearest-support projections for model outputs
as diagnostics. A class label from projecting neural predictions is not
an assertion of sparse recovery. Report the learned coefficients for
the basis/hybrid heads, projected coefficients for implicit fields and
direct estimates for sparse fits. DOP853 labels use relative tolerance
2×10⁻¹² and absolute 2×10⁻¹⁴, with a 100× looser run and absolute
difference gate 2×10⁻⁶. No tuning follows confirmation.
## D · Phase readability and the COSMOS propagation gap

The PR #7 H2 phase audit used already scored examples. Test its mechanism
on a fresh population. Preserve the original LatentFlow (3→8→3, width 16)
and eight RK4 advances of 0.1 with observable MSE over times 0 through 8
including the observed stiffness channel. The base needs no auxiliary.
Use the original 300 × 16 FP64 budget. Compare the following.

* Extra reconstruction of all eight future training states through D∘E
  (weight 1). The original forecast loss remains active.
* Original H2 predictor (EMA 0.99, weight 0.05 at steps 1,4,8), its
  detached counterpart and joint training with extra reconstruction.
* Match auxiliary encoder gradient norm to 10% of primary encoder norm
  before clipping with a detached scalar, capped at 100. Compare authentic,
  different-orbit shuffled and explicit observable targets, with identical
  head size. Include matched near (1) and far (8,16,32) horizons.
  For multi-horizon prediction divide each lag by the largest trained lag.
* Match the actual RK4-propagated codes to stopped online encodings at
  1,4,8 at the same encoder gradient ratio. This tests supervision on the
  deployed path. Also extend observable training to 32 steps as an explicit
  larger-compute comparator. Include a supplied invariant rotation with
  learned frequency from κ, exact rotation with known rate and persistence.

Primary population has larger radii and unseen κ jointly. Compare the
reconstruction arm with base for re-encoding error at 192 (lower).
Compare norm-matched predictive learning with base, detached, norm-matched
shuffled and norm-matched observable on free NRMSE and mean circular
squared chord through step 192 (lower). Require **all eight** favorable
intervals for a benefit beyond these controls. No post hoc choice among
weights, horizons or modes. Prespecify joint minus reconstruction, direct
propagation supervision minus matched prediction, near/far minus matched,
extended observable training and structured rotation as diagnostic
contrasts. Keep JEPA off by default.

Record encoder gradient norms and cosines at step 1 and multiples of
ten. Diagnose the entire free forecast before offline teacher re-encoding.
For true coordinates y, re-encoding r=D(E(y,κ)) and free forecast f,
normalize each of ‖r−y‖², ‖f−r‖² and 2(r−y)·(f−r) summed over time by
Σ‖y‖², at prefixes 1, 8 and 192. Require closure to numerical precision.
The signed term prevents a causal attribution from squared errors.
Measure phase and amplitude, frequency error when resolved, latent spectrum,
phase variation, energy, prediction skill against persistence and decoder
singular values. Compare trained decoding with a ridge probe from training
contexts and an offline local inverse of the frozen encoder from a fixed
initial guess. Successful inversion on sampled codes is evidence of
readability only. An unsuccessful local solve cannot establish information
loss. Do not infer phase from invariants alone.

For a disjoint forced stress panel compare raw deployment and removal
and restoration of a **supplied** off-resonance particular solution.
The latter knows forcing and the response formula. Treat them as views of
the same base orbits. Record work balance on the observed coordinates.
The structured rate model has privileged factorization, including a
separate observable phase carrier. No auxiliary, inverse or verification
routine runs in the default product path.
### D locked design

The [thirteen-model grid](configs/autonomy_signals.json) uses three pilot
and five confirmation seeds. Each seed gets 320 training views (80 orbits)
presented 15 times, lr 0.004, fixed clipping separately on predictor and
backbone, width-16 H2 MLPs, 8 latent channels and a width-16 auxiliary
predictor where applicable. Record the achieved gradient ratio every ten
steps and at step 1. Use zero weight at zero auxiliary norm in matched
arms. Count repeated reconstruction terms separately. The direct
propagation intervention uses normalized squared chord and stopped online
targets. The rotation comparator uses only observed κ to predict rate
and the same eight-step observable supervision. No variance penalty.

Use four quarter-turn views per orbit, 32 orbits per confirmation panel,
stratified within four stiffnesses. The training radius range is 0.4–1,
the scale range 1.6–2.1. Stiffness levels 0.64, 0.81, 1.21, 1.44 shift
to 1.69, 1.96, 2.25, 2.56. Exclude earlier radii. Track C uses off-grid
coefficients. The joint panel combines both shifts. The forced panel
uses the training range with fresh radii. Drive the normalized momentum
with A cos(2.3t) − B sin(2.3t), amplitude 0.20–0.40 and random phase.
Check all analytic references against tightened DOP853 and enforce
10⁻⁷ maximum discrepancy. Keep the unmodified forced view and the
supplied-correction view separate in tables. Never pool those views.

Use the inherited ridge parameter 0.001. Initialize the local inverse at
the training mean and take twelve damped Gauss–Newton steps with 10⁻⁸I
added to the normal matrix and increment norm capped at 1. Report maximum
input error <10⁻⁷, code residual and singular values separately. Assess
flow-code skill against the starting online code and predictor skill
against the starting target code at each head's own lags. Skill is
1 − error/persistence error using squared chord. Abstain where the
denominator ≤10⁻¹². Average within orbits before inference on effects.
The [design index](results/autonomy/signals/design/index.json) binds
generated observations, labels, negative-control permutations and banks.
## E · Can a learned positive metric transfer across a chart overlap?

Plane, polar, circle and sphere compatibility/transport tests and an
independent Gauss equation check precede this registration. The separate
SO(3) test is limited to a free rotor with scalar inertia. Restrict
learning to a sphere of radius 2.5, outside the PR #6 range. Predict
free geodesics from measured position and tangent velocity. Use both
stereographic charts of each held orbit. Fit on a single chart with
coordinate norm <1. Evaluate its reciprocal-radius overlap in the other
chart on the **same** initial condition, then test faster orbits. The
unit of inference is a whole angular speed. Re-orientations and chart
changes cannot add independent cases.

Compare a Cartesian acceleration MLP, projected deployment of that
same network, a chart acceleration MLP, an SPD field
gθ=LθLθᵀ+10⁻⁴I, a second SPD field with extra squared-speed measurements
and a rotationally symmetric conformal SPD field. Use the exact chart
and embedding derivatives to compare accelerations in common ambient
units. A supplied metric with local RK4 and an exponential-map control
bound integration error. Use the same updates, examples and final step
for every learned field. Geometry, chart choices and the rule generating
geodesics are supplied where used. No arbitrary-metric Verlet step.

Primary comparison is the radial conformal prior against generic SPD
on held overlap rollout NRMSE (lower). Also compare the calibrated SPD
field against generic SPD on **absolute-scale relative metric error**
on the training-side chart, and the generic SPD field against direct
chart acceleration on overlap NRMSE. Record chart consistency, raw and
gauge-normalized errors, curvature, condition numbers, constraint errors
and losses of chart validity. Scalar multiplication of a metric leaves
its unforced connection unchanged. A single scale observation can fix
only this one ambiguity. Additional speed supervision is a separate
experimental condition and does not count as trajectory-only learning.
No Lorentzian interpretation.
### E locked design

Use the [fixed CPU grid](configs/autonomy_metrics.json) with 320 training
initial conditions, 32 validation examples, 300 updates, batch 16 and
lr 0.003. Use ambient acceleration MSE divided by R². Calibration adds
the squared difference between `uᵀgθu` and measured ambient speed
squared, normalized by R⁴. The factor network uses width 24 and
softplus diagonal (a scalar function of coordinate norm squared for
the radial arm). Evaluate absolute Frobenius relative error, also
rescaling g by `(2R)²/(tr g(0)/2)`. The latter uses one supplied pole
calibration. Recompute curvature scaling analytically. Both overlap
views have the same parameters and use no new fit.

Coordinate norm is uniform in [0.45,0.90] on the first patch. Angular
speed is uniform on [0.4,1.1] or [1.25,1.70] for transfer. Draw azimuth
and tangent direction uniformly. Use ten pilot and 24 confirmation
geodesics per speed range. Integrate 16 RK4 steps through 0.8 time units.
Keep each chart fixed during integration. A coordinate norm above 8,
condition number above 10⁶ on a learned field, nonfinite result or
state component above 100 stops the affected path, scoring 5. Otherwise
use the same state NRMSE convention as C capped at 5. Report when
the reference itself leaves the chart budget. Do not credit projection
for successful dynamics solely because the sphere constraint holds.
Independent references and refinement use the PR #6 ambient DOP853
and complex-exponential solvers, agreement ≤10⁻⁹.
See [new groups and checks](results/autonomy/metrics/design/index.json).
## F · Bounded, goal-directed derivation search

Give the searcher the two sides of an identity, the requested domain
and finite budgets. Reaching a symbolic equivalent by an arbitrary
operation is insufficient. A solution must transform the source into
the **specified ordered tree** using the registered local moves. Unlike
the PR #6 regression, this is a target-directed task with reversible
moves and cycles. Proving a given transformation does not discover a
new law. No hidden derivation or destination address is supplied.

Use the PR #6 expansion and contraction library, adding commutation,
reassociation, square collection, extraction of shared factors and
restricted removal of an explicit nonzero divisor at the root.
Limit proposals to parsed and typed expressions. Require legal
provenance and an independent SENTINEL verification without outstanding
obligations for each expanded edge. Reject a dropped domain even for
algebraically cancelling factors. Keep failed attempts, remaining
obligations and complete successful paths inspectable. No external
corpus or arbitrarily executed model text.

Compare greedy visited-state search with compact, inner, outer, goal
distance, learned ranking and learned cost-to-go priorities. Add
breadth-first search and width-two beams with the same deterministic,
ranking and value priorities. Count every expanded state and every
verification request. Compare at 12 nodes/16 calls, with early-budget
diagnostics at 5/6. Measure exact verified success, unconditional calls
and expansions, conditional proof length, rejected proposals and
obligations. No reward for an unresolved or unsupported path.
Independent coefficient maps check the endpoints and accepted edges.

For training use single local subgoals in distracting contexts. Supply
only the development search distances, truncated at three remaining
steps, to supervise ranking and cost-to-go. For held-out evaluation,
compose independently written subproofs with different first moves and
lengths. Freeze unique polynomial groups, masked problem structures and
the witness sequences. Training and learned scoring never see evaluation
witnesses. Group dependent views before comparisons. Primary hypotheses
on composite identities favor learned ranking and cost-to-go over
greedy goal distance and their beams over the goal-distance beam, on
verified success. Preserve all ties, negative results and comparisons
with the fastest deterministic methods.
### F locked design

Use [the registered grid](configs/autonomy_search.json) and
[committed problems, witnesses and training banks](results/autonomy/search/design/index.json).
There are 790 new canonical identities across the three stages. Exclude
the earlier polynomial keys and those used in A–B. Reject reuse of either
masked endpoint shape by another identity. Check all 1,679 witness steps
during generation. The main panel has 12 pilot and 32 confirmation
problems. The latter have nine different first witness rules and require
two to five steps along the constructed paths. The separate deep panel
uses six to eight steps. A quotient panel checks retention of a nonzero
assumption. Witness length is an upper bound on shortest path length.
Any policy may reach the ordered target by a different checked route.

Use 320 training instances, 24 validation instances, two width-24 networks,
300 updates, batch 16 and learning rate 0.003. Give the value network
only successor and target features. Give the ranker current-state and
local-action features as well. Supervise with mean squared residual
against truncated syntactic distance or cross-entropy against the uniform
distribution on minimum-cost moves, respectively. Equal verification
budgets are ceilings. Record candidates and actual calls separately.
The early-success diagnostic asks whether the full-budget run reached
the target within both smaller counts. It does not rerank with less
budget. Rebuild every archived proof independently of the policy and
check rule, site, domain, SENTINEL report and polynomial map.
