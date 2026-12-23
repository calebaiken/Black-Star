# What Black Star learned to select

**Research branch** `research/autonomous-compositional-intelligence`

**Base** [`research/jepa-auxiliary` at d01a378](https://github.com/calebaiken/Black-Star/commit/d01a37864dbb06544a4bf2aa1a34216db16a0263) · Black Star 0.5.0 · CPU only

[First 72 primary comparisons](results/autonomy/overview/primary.md) · [Full precision and paired differences](results/autonomy/overview/primary.csv) · [Eight later comparisons](AUTONOMOUS_OCCURRENCE_REPORT.md) · [Protocol](AUTONOMOUS_INTELLIGENCE_PROTOCOL.md) · [Follow-ups](AUTONOMOUS_IDENTIFICATION_FOLLOWUPS.md) · [Derivations](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md) · [Reproduction](AUTONOMOUS_INTELLIGENCE_REPRODUCTION.md)

**The clearest transfer was local.** A 7,719-parameter reader learned where to
apply supplied differentiation rules. With no product–chain examples, it
recognized the complete plan and returned a verified derivative on 99.375%
of the held-out combinations. Moving the deciding leaf seven edges away
exposed a sharp failure. A smaller network that passes a learned scalar
up the tree solved both derivatives on every distant pair. The same weights,
applied once per node, also succeeded on new pairs at depths 11–13.

**Correct answers concealed incorrect decisions.** At greater depth, both
derivatives passed on 100% of pairs but only 84.44% had two canonical plans.
One seed accounts for the entire gap. A separate analysis of the learned
weights explains why extra inactive operations could leave answers intact.
A [later experiment](AUTONOMOUS_OCCURRENCE_REPORT.md) found that
distinguishing repeated operators by position helped individual decisions.
Access to the learned state at each operator mattered more for solving a
pair of related problems.

**Physical identification depended on the evidence and the candidate library.**
Nine clean observations plus the right sparse library recovered all in-family
systems under the registered support restrictions. The neural models struggled
to separate laws with a common initial force. A supplied response statistic
helped on clean, weak repulsion and failed under noise. In the latent experiment,
a lower trajectory error came with less predicted power and worse phase.
The predictive auxiliary stays disabled. Neither a learned metric nor a learned
proof policy consistently beat simple controls.

## What ran

The [entry audit](results/autonomy/baseline/audit.json) records the live
remote tips, seven open stacked PRs, two successful CPU workflows for the
parent, a clean checkout, 291 commits beyond main and 924 inherited tests
passing before development. Main and `v0.3-dynamics` pointed to `25f5976`.
The seven-PR stack was preserved. This branch changes no inherited scientific
measurement, package release, default JEPA behavior, NEXUS contract or
external client.

An archived checkout of the parent reran the previous
[composition](results/autonomy/baseline/composition.json.gz) and
[JEPA](results/autonomy/baseline/jepa.json.gz) experiments. The 408 and
558 fits respectively repeated 306,600 updates in total, matching all
1,061 and 1,386 weight digests. Of those files, 635 and 803 matched
byte-for-byte. The rerun also matched the composition tables and 602
JEPA prediction digests. Historical restoration covered 2,321 geometry
and composition checkpoints, the JEPA archive and 45 exported backbones
on 135 panels. Those are regression checks. All new claims below have
new evaluation groups.

| Training study | Pilot seeds | Confirmation seeds | Fits | Parameters per fit | Fixed rate | Numeric type |
|---|---|---|---:|---:|---:|---|
| [Programs](configs/autonomy_programs.json) | 1301–03 | 1311–15 | 80 | 7,719–10,791, Small 126,336 | .002, Small .0005515 | FP32 |
| Order, development only | same | same | 24 | 7,719 | .002 | FP32 |
| [Reach](configs/autonomy_reach.json) | 1801–03 | 1811–15 | 32 | 7,675 or 7,719 | .002 | FP32 |
| [Laws](configs/autonomy_laws.json) | 1401–03 | 1411–15 | 88 | 2,400–4,302 | .003 | FP64 |
| [Response](configs/autonomy_response.json) | 1901–03 | 1911–15 | 56 | 2,675 | .003 | FP64 |
| [Signals](configs/autonomy_signals.json) | 1501–03 | 1511–15 | 104 | 697–1,787 | .004 | FP64 |
| [Metrics](configs/autonomy_metrics.json) | 1601–03 | 1611–15 | 40 | 673–843 | .003 | FP64 |
| [Search](configs/autonomy_search.json) | 1701–03 | 1711–15 | 16 | 1,273 or 2,569 | .003 | FP32 |
| [Routes](configs/autonomy_routes.json) | 2001–03 | 2011–15 | 16 | 1,273 or 2,569 | .003 | FP32 |
| [Sites, separate follow-up](configs/autonomy_sites.json) | 2101–03 | 2111–15 | 56 | 7,675–9,799 | .002 | FP32 |

Every fit used 300 single-threaded CPU AdamW updates, batch 16, default
betas, weight decay .01, constant rate and gradient clipping. Seeds fix
module initialization and paired banks. Evaluation uses the final step.
[Height](configs/autonomy_height.json) reused reach weights without fitting.
The [budget table](results/autonomy/overview/budgets.csv) separates examples,
supervised tokens, scalar labels, auxiliary vectors and CPU costs.
Architecture, supervision and useful information differ in several contrasts.
The [sites budget](results/autonomy/sites/overview/budgets.csv) records its
seven readers separately. Equal updates can involve different computation.
No Genesis or Proto fit ran.

The [chronology](results/autonomy/chronology.json) and [height lineage](results/autonomy/height/lineage.json)
locate commitments to the scorer, generator, data, training schedules,
pre-inference weights, pilots and confirmation decisions. Training and
inference never receive held-out reference files. Only named oracle controls
get supplied information. The grader computes diagnostic replacements
separately. First scores stand, including misses, unsupported checks and
truncated or unstable results. The data and generators are now public
regression fixtures.

### Reading the comparisons

Each primary effect uses a within-seed, within-group difference. We average
dependent views before inference and use 4,000 paired percentile resamples
of seeds and whole groups, respecting strata. A deterministic control is
shared across seeds. The brackets below are central 95% intervals. A
directional hypothesis gets support only when its interval lies strictly
in the registered direction. A constant interval of [1, 1] records
saturation in this finite sample. It says little about unseen generators.

Of the first 72 primary contrasts, 43 favored the registered direction, 24 included
zero and 5 lay wholly in the opposite direction. Many share observations,
arms or hypotheses. These counts describe the [complete primary table](results/autonomy/overview/primary.md).
They are neither independent tests nor a multiplicity-adjusted discovery
rate. Numerical and mechanism checks below use the same first outputs where
specified. The follow-ups `reach`, `response` and `routes` had separate training
seeds and new problems. `height` used fresh inputs only. We then registered
[eight more contrasts](results/autonomy/sites/overview/primary.csv) on
`sites` with new pairs and seeds. Three supported the registered direction
and five included zero. The first table remains unchanged.

## A–B · Learning decisions over a supplied syntax

[Program means](results/autonomy/programs/confirm/review/means.csv) ·
[Per seed](results/autonomy/programs/confirm/review/per_seed.csv) ·
[Error locations](results/autonomy/programs/localization.json.gz) ·
[Example trace](results/autonomy/height/example.json)

The [prior reader](COMPOSITION_REPORT.md) could copy operands yet miss an
entire class of inner shifts. Giving it the power location raised recognition
to 90% on a different test. Here every binary occurrence is a candidate.
The network learns expansion, operation and both dependency flags. No location,
numeric value, variable name or reference structure enters the ordinary
pointer. The parser supplies syntax. The executor supplies the derivative
rules and exact arithmetic. The grader requires both an independent coefficient
match and a SENTINEL check on the original domain.

![Learned decision tree for the requested derivative](results/autonomy/figures/plan.svg)

In the example above the learned expansion sites are 1, 2, 6 and 13. The
first power has a simple base. The other two have inner operations. The
constant factor 5 remains in the product without contributing a derivative.
The [stored trace](results/autonomy/height/example.json) uses seed 1811,
one upward sweep and the original real domain. The eight upward weight sets
also passed the example in the [separate interval study](results/autonomy/reach/enclosures.json.gz).
The example illustrates behavior and is excluded from the primary denominator.

### First test of a new composition

Training separated products of dependent factors from products containing
a nontrivial chain. The main test used 32 new masked tree groups, each with
three literal draws and three views including renaming and commutation.
There are 96 problems and 288 expressions, **32** resampling units per
seed. The [audit](results/autonomy/groups.json) checked archived and current
source, target, layout and shape keys, 2,268 program annotations across
stages and another 1,188 in reach. Exact forward-mode dual arithmetic at
27 nonzero integers independently checked each bounded Laurent identity.
The [height audit](results/autonomy/height/groups.json) adds 756 expressions.
The check is decisive here because clearing x² gives a polynomial of degree
at most 26. It has no general implication for functions outside this language.

| Confirmation reader | Addresses | Both bindings | Rules | Whole plan | Verified |
|---|---:|---:|---:|---:|---:|
| Pooled + kind | 0% | 68.75% | 68.75% | 0% | 0% |
| Small, answer tokens only | — | — | — | — | 0% |
| Local pointer | 99.375% | 100% | 100% | 99.375% | 99.375% |
| Attention | 100% | 100% | 100% | 100% | 100% |
| Iterative | 100% | 100% | 100% | 100% | 100% |
| Oracle location | 100% | 100% | 100% | 100% | 100% |
| Deterministic selection | 100% | 100% | 100% | 100% | 100% |

The paired difference for pointer versus pooled on both endpoints was
+99.375 percentage points [96.25, 100]. **This comparator has a severe
architectural limitation.** A [post-fit enumeration](results/autonomy/programs/pooled.json)
relaxed the pooled head to any fresh table of decisions per input, sharing
only the logits tied by operator kind. Only 1 of 32 groups permits a joint
plan and 2 of 32 permit an equivalent derivative even with that freedom.
All 4,140 confirmation programs from this head respected the aliasing.
Most of the deficit is forced by this readout. Other ways to use global
context remain open. Attention and iteration each gained 0.625 points
[0, 3.75] over the pointer. The Small comparison changes both supervision
and available computation. It generated answer tokens without an executor,
with 81,040 answer and EOS targets versus 127,120 structural labels per
confirmation fit.

![Joint-example learning curve and distant paired decisions](results/autonomy/figures/selection.svg)

Zero, one, two, five and ten distinct joint examples produced the same
87.5% pilot and 99.375% confirmation mean at every dose. Each replaced
case appeared ten times. Literal inventory, label count, bank order and
updates were matched. Only one set of joint examples was sampled per
stage. These flat curves near ceiling cannot establish general sample
efficiency. In the [development order comparison](results/autonomy/programs/confirm/order/review/means.csv)
strict training reached 80% on products and 98.75% on local problems
just before the shared practice block. Interleaving and replay reached
100%. All reached 100% after the final 60 updates. No separate held-out
curriculum conclusion follows.

### Where plans and answers disagree

* On the main panel seed 1312 over-selected one subtraction from a compound
  constant across all nine views of one group. The resulting plan was
  inconsistent and the executor abstained. Supplying the correct expansion
  flag offline repaired it. The original score stays unchanged. Renaming
  and commutation produced no pointer success flips.
* The zero-dose pointer verified 100% on separate operations and 98.75%
  on the restricted quotient panel. Only `P(x)/x` on an explicit nonzero
  real domain was supported. The hole at zero survives cancellation.
  Eight scope probes distinguish missing assumptions, malformed syntax,
  unsupported inputs and zero division.
* On harder nesting, every pointer plan matched. Only 59 of 60 literal
  draws verified even for the exact control. The estimate for
  `(3+(x-4*x)**4*x)**3` was 4,913 syntactic terms against a 1,024 cap.
  SENTINEL abstained. A [counterexample test](tests/test_autonomy_counterexamples.py)
  checks a shorter proof using an independently verified inner identity and
  rejects a corrupted coefficient. There is no retroactive credit.

### Does the reader use distant information?

[Reach results](results/autonomy/reach/confirm/review/means.csv) ·
[Error consequences](results/autonomy/reach/consequences.json.gz) ·
[Depth extrapolation](results/autonomy/height/confirm/means.csv) ·
[Individual depth results](results/autonomy/height/confirm/per_seed.csv)

Swapping a variable and a literal can flip the expansion decision at the
root without changing symbol counts. At distance seven a six-round root
sees the same inputs in both partners. At most one root can be right. We
compared four fits on 48 new pairs per panel, with identical exposure and
paired initial tensors within a reader family.

* At shallow subtractions the six-round upward model improved both-root
  accuracy from 38.33% to 100% and verified-pair accuracy from 53.75% to
  100% [difference 32.08 to 60.42 points].
* At distance seven the conventional pointer achieved zero both-root
  success even after ten rounds. Both answers verified on 39.58% at six
  rounds and 37.08% at ten. Conjoining the ten-round pointer's predicted
  bindings offline increased the latter to 49.17%. The root still failed
  on at least one partner of every pair. Extra reach alone was insufficient.
* The ten-round upward reader got both roots and both derivatives right
  on every distant pair. Verified-pair success improved by 62.92 points
  [47.08, 78.33] over the ten-round pointer. The six-round upward reader
  had zero paired successes here. Both upward training runs per seed
  produced identical weights, optimizer and history because every training
  tree had height at most six. The comparison isolates extra inference
  rounds for these weights. There are eight distinct upward fits across
  stages, each computed twice.
* The ten-round upward model matched both canonical plans on 87.08% of
  distant pairs. Its 108 noncanonical expressions out of 1,440 had 120
  incorrect instructions, all on inactive constant subtrees. Applying the
  typed operator with neither derivative active gives zero, as does STOP.
  The end result cannot tell those paths apart.

To test extension beyond the trained radius, we froze a further 90
confirmation pairs with swaps at depths 11, 12 and 13, three root operators,
and both original domains. At its original ten rounds, the upward model scored zero on both paired
root and verified success. The conventional pointer also scored zero on
both when extended to fourteen rounds. A single scheduled upward pass scored 100% on both
endpoints. Each of the four differences was +1 [1, 1]. One comparator has
a known blind spot. The extended conventional pointer could see the distant
leaves. The comparisons have different compute costs.

The [audit](results/autonomy/height/checks.json) matched every scheduled
decision to fourteen synchronous upward rounds, including errors, for
both training radii across 1,296 pilot and 5,400 confirmation programs.
The scheduled pass evaluated 25,380 dependency rows per confirmation job
versus 421,200 including padding for fourteen synchronous rounds. Pairwise
plan accuracy was 100% for four seeds and 22.22% for seed 1814. All 273
incorrect plans from that seed used redundant inactive instructions, 396
sites in all. There was no failure of the graded derivative. Redundant
instructions remain incorrect for the structural endpoint.

### Why execution could be right when the plan was wrong

Two independent interval calculations examined the stored networks
[under explicit assumptions](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md#when-does-an-upward-recurrence-suffice).
An [outward enclosure](results/autonomy/reach/enclosures.json.gz)
bounded the scalar messages over complete subtrees. Each model also
executed 780 small concrete examples correctly, with only 726–736
canonical plans. A [directed-decimal calculation](results/autonomy/reach/regions.json.gz)
checked closure over 312 ordered contexts, first in ideal arithmetic
and then allowing absolute errors of 10⁻⁶ at the specified operations.
The smallest perturbed margins exceeded 0.0122 on expansion, 2.30 on
the gap to a disallowed rule and 0.000046 on closure. The same argument
cannot force the preferred STOP label. A concrete counterexample is
`x+((2*2)*(2*2))`.

These are sufficient conditions on the named weights, typed grammar,
complete child information and arithmetic model. The proof does not
bound every actual floating-point kernel, show that an arbitrary input
will parse, guarantee a verifier will finish or infer a rule from scratch.

### Can the reader distinguish repeated operators?

The [separately registered follow-up](AUTONOMOUS_OCCURRENCE_REPORT.md)
compared seven readers on 54 new leaf-swap pairs. A pooled reader given
a distinct input position per site resolved 9.08% of contrasting same-kind
decisions, up from zero. Encoding positions before pooling still left
verified-pair success at zero. Adding each site's own learned state raised
it to 52.84% [difference 40.25 to 64.69 points] with the same parameters,
initialization and supervision. Only 0.25% of paired plans were canonical.

The original pointer verified 58.15% of pairs. In all 543 of its verified
but noncanonical expression predictions, every local derivative was
already correct. It often expanded a constant branch needlessly. These
counts include dependent views and seeds. The upward reader verified
both answers in every case. Weighting STOP more heavily increased its
strict plan score from 79.26% to 90.74%, entirely in one seed. The
interval included zero. The [signed error audit](AUTONOMOUS_OCCURRENCE_AUDIT.md)
was specified after observing the aggregate scores.

## C · Identifying physical laws from matched histories

[All fields](results/autonomy/laws/confirm/review/means.csv) ·
[Recovered coefficients](results/autonomy/laws/confirm/review/estimates.json.gz) ·
[Per seed](results/autonomy/laws/confirm/review/per_seed.csv) ·
[Reference solver checks](results/autonomy/laws/design/index.json)

The previous Duffing study found that two coefficients in a supplied
correct basis could outperform a larger neural potential. Here even the
generating family can change between episodes. In dimensionless units,
100 oscillator episodes came in 20 groups of five laws sharing the initial
state and force. Eighty graph episodes came in 20 groups, each with an
initially attractive pair and an initially repulsive pair. The initial
measurements within each pair agree. Any method seeing only that instant
has an irreducible within-pair error. Later observations may distinguish
them. Both location and velocity **and measured forces** are available.

The oscillator dictionary contains linear, cubic, velocity and sinusoidal
forcing columns. For graphs it contains constant, squared-length and
screened radial forces. The [derivation](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md#what-is-supplied)
gives the sign conventions, energy and work checks. Neural training uses
force supervision at independent probe states. The sparse observer fits
the prefix directly from its supplied dictionary, with no cross-episode
training. The known-law control receives the actual coefficients and law.

| Clean in-family method | Oscillator force | Oscillator rollout | Graph force | Graph rollout |
|---|---:|---:|---:|---:|
| Initial frame, learned coefficients | .1047 | .3268 | 2.026 | 1.357 |
| Direct network | .1174 | .5485 | 1.267 | .5080 |
| Central equivariant | — | — | 1.156 | .2503 |
| Potential gradient | .1117 | .3360 | .6696 | .2162 |
| Learned coefficients | .1041 | .3071 | 1.362 | .2626 |
| Bounded correction | .1035 | .3063 | 1.298 | .2615 |
| Sparse, 1 frame | .0945 | .2790 | .3307 | .1863 |
| Sparse, 9 frames | 5.06 × 10⁻¹⁶ | 5.74 × 10⁻⁷ | 3.73 × 10⁻¹⁶ | 9.41 × 10⁻⁵ |
| Supplied law | 3.89 × 10⁻¹⁷ | 5.74 × 10⁻⁷ | 1.32 × 10⁻¹⁶ | 9.41 × 10⁻⁵ |

Force is episode-relative probe NRMSE. Rollouts use 240 oscillator RK4
steps or 100 graph kick–drift–kick steps, with post-start state NRMSE
capped at 10 and failed paths charged 10. The tables retain uncapped
conditional metrics, coverage, one-step error, phase, frequency and
coefficient diagnostics. The solver reference used adaptive DOP853.
The largest tightening discrepancy across these designs was 4.00 × 10⁻⁹.
The harmonic limit agreed within 1.30 × 10⁻¹². Independent potential
gradients agreed with the force labels within 3.56 × 10⁻¹⁵.

Sixteen of twenty directional intervals favored the registered method.
The other four are important. The history-conditioned basis showed
little oscillator force change versus its initial-only counterpart,
−.00065 [−.00560, .00407]. On graphs the rollout contrast against
the initial frame included zero. Neither the learned basis nor the
equivariant force head had a resolved graph force benefit over direct
regression. The graph potential improved both endpoints. Its rollout
difference versus direct was −.292 [−.362, −.226].

### Mechanics and identification are different checks

* On graphs the equivariant model had mean normalized equivariance defect
  2.64 × 10⁻¹⁵, momentum drift 7.36 × 10⁻¹⁶, angular momentum drift
  4.75 × 10⁻¹⁶ and conditional symplectic defect 6.24 × 10⁻¹².
  Its force NRMSE was still 1.156. Symplecticity here holds the observation
  context fixed and is tested in canonical variables.
* On the conservative oscillator subset the potential model's energy
  drift was 2.43 × 10⁻⁸ against its own energy and .0109 against the
  true energy. Its open-system work residual was .311. A position-only
  potential has no dissipative or driving term. The sparse observer's
  corresponding work error was 3.49 × 10⁻⁵. No energy-conservation
  requirement was imposed on an open trajectory.
* The sparse observer passed all registered corroboration gates on clean
  known families at nine frames. Mean coefficient RMSE was 2.69 × 10⁻¹⁶
  for oscillators and 8.71 × 10⁻¹⁷ for graphs. Four clean oscillator
  frames or two clean graph frames sufficed in this panel. At one frame
  no episode passed. Larger scales and unseen star topology retained
  nine-frame recovery within the library. The learned graph basis failed
  on 37% of large-scale episodes. The softening oscillator starts inside
  a local barrier. Surviving a finite integration cannot establish global
  confinement.
* No noisy or withheld-law episode passed the exact-data sparse gate.
  On the new quintic and saturating oscillator panel the nine-frame sparse
  rollout averaged .0237 with force error .135. On withheld Gaussian
  graph interactions these were .283 and .483, including 2.5% failed
  trajectories. A plausible path can come from the wrong force law.

### Why weak repulsion failed

An [exploratory split](results/autonomy/twins/confirm/means.csv) subtracts
the within-pair average force before assessing the difference. Skill is
one minus the centered prediction MSE divided by the centered truth power.
Zero means predicting the same field for both laws. The initial learned
basis moved with the true response for attractive pairs (gain +.76) and
against it for repulsive pairs (−.98). The distinguishing signal powers
were about .268 and .0000343, respectively.

The [new response study](results/autonomy/response/confirm/review/means.csv)
used the same 2,675-parameter network, initial weights, exposure and
optimization schedule on 32 independent graphs per panel. We changed weighting, feature scale and supplied statistics.
All eight primary intervals on clean repulsive pairs favored their
registered direction.

![Weak repulsion with clean and noisy history](results/autonomy/figures/response.svg)

Weighting by an observable initial force scale reduced clean repulsive
force error from 1.722 to .761. It *increased* attractive error from
.245 to .346. Scaling inputs and outputs as well reduced repulsive error
to .234. The exact initial constraint brought that to .211. Skill still
averaged −.049. Adding a supplied regularized slope estimate reduced
error to .0792 and raised skill to +.918, a paired improvement of
+.968 [.826, 1.073]. This supplies part of the identification algorithm.
The projected repulsion class was still wrong throughout. Under force
noise the trend model's skill fell to −.527 and a snapshot-only fit
beat its force error, .317 versus .510. The sparse observer's noisy
skill also turned negative.

A subsequent [set-valued diagnostic](results/autonomy/confidence/sets.csv)
relaxed the graph supports to signs and their closures. A constant negative
coefficient can lie on the boundary of an affine family. All first frames
admitted multiple supports. Nine clean frames left 25% ambiguous even
at full column rank. On the noisy response panel the confidence sets
included the true family in 126 of 128 episodes, 64 were singletons and
two were empty. On the nine-frame withheld Gaussian panel all sets were
empty. The [conditional coverage argument](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md#conditional-uncertainty-over-graph-supports)
assumes exact states, known independent Gaussian force noise and membership
in the candidate library. It does not assign probabilities to laws or
provide simultaneous coverage across prefixes.

## D · Reading phase and predicting phase

[Signal metrics](results/autonomy/signals/confirm/review/means.csv) ·
[Per fit gradient and spectrum summary](results/autonomy/overview/signals.csv) ·
[Attenuation study](results/autonomy/amplitude/confirm/means.csv)

PR #7 found no complete JEPA benefit in nine settings. We used new harmonic
orbits and the same H2 latent flow. The primary joint shift raises both
the radius and stiffness. Each of 32 orbits supplies four quarter-turn
views. The 192-step free forecast sees only the initial state, stiffness
and time step. Reconstruction and probe calculations run afterward.
The [error identity](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md#d--what-does-the-latent-trajectory-retain)
uses the difference between re-encoded truth and truth, between forecast
and re-encoded truth, and their signed inner product times two. Absolute
closure error was below 2.1 × 10⁻¹⁵ in confirmation.

| Joint shift | State NRMSE | Circular MSE | Final amplitude ratio | Absolute phase drift, rad | Reconstruct | Propagate | Cross |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 1.118 | 1.946 | .449 | 19.31 | .194 | .600 | .462 |
| Extra reconstruction | 1.112 | 1.994 | .398 | 17.07 | .181 | .587 | .474 |
| Fixed predictive weight | 1.119 | 1.980 | .419 | 19.52 | .196 | .597 | .465 |
| Joint | 1.125 | 1.990 | .474 | 17.49 | .182 | .613 | .472 |
| Matched | 1.102 | 1.964 | .394 | 19.53 | .196 | .562 | .463 |
| Detached | 1.118 | 1.946 | .449 | 19.31 | .194 | .600 | .462 |
| Shuffled | 1.111 | 1.945 | .444 | 19.34 | .194 | .584 | .461 |
| Observable auxiliary | 1.122 | 1.947 | .506 | 19.40 | .194 | .607 | .461 |
| Near target | 1.101 | 1.964 | .387 | 19.39 | .195 | .559 | .463 |
| Far targets | 1.104 | 1.950 | .404 | 19.24 | .196 | .564 | .464 |
| Supervise deployed codes | 1.144 | 1.959 | .498 | 12.40 | .195 | .644 | .473 |
| 32-step observable training | 1.127 | 1.912 | .523 | 13.36 | .239 | .573 | .460 |
| Supplied rotation, learned rate | .695 | .655 | 1 | 1.34 | — | — | — |
| Persistence | 1.417 | 2.009 | 1 | 27.84 | — | — | — |
| Known rate and rotation | <10⁻¹⁵ | <10⁻³⁰ | 1 | <10⁻¹⁴ | — | — | — |

The last three columns are mean normalized squared-error contributions.
They add to mean normalized MSE before rounding. Squaring a mean NRMSE
gives a different quantity. An unresolved prediction for a resolved
target incurs the maximum circular error of four. All directions were
resolved on this panel. Unwrapped phase drift also needs each increment
to be unambiguous. That test retained 99.22% of base and 98.91% of
matched trajectories, so their drift means are conditional.

![Paired state and phase differences and the amplitude decomposition](results/autonomy/figures/prediction.svg)

* **The joint criterion failed.** Matched learning reduced NRMSE against
  all four primary controls. Against base the difference was −.01550
  [−.02989, −.00213]. Circular squared chord error *rose* by .01870
  [.00567, .03134]. It also rose against detached and shuffled. The
  observable contrast included zero. Only four of eight necessary
  intervals favored matched prediction. The independently registered
  reconstruction endpoint improved by −.01255 [−.01947, −.00568].
* **The starting code remained readable.** Local inversion recovered
  every sampled joint-shift initial input to within 10⁻⁷. Base and matched
  quadrant probes reached 97.5% and 98.28%. The two-coordinate decoder
  condition numbers averaged 1.64. Effective ranks were 2.17 and 2.16
  in eight channels, mean variances .368 and .385, and within-orbit
  fractions .975 and .976. None of the 360 confirmation spectra met
  the collapse or phase-blindness flags. These empirical checks support
  local readability. They cannot establish global injectivity.
* **The head and the deployed path differed.** Matched head skill
  relative to code persistence was +.639 on its own lags. Shuffled
  head skill was −2.009. Deployed flow skill was .397 and .395,
  respectively. Training the flow codes directly raised their measured
  skill to .534 but worsened state error. The positive cross terms show
  that propagation and reconstruction errors did not cancel in the
  mean. They preclude attributing the entire gap to either component.
* **Gradient size alone was insufficient.** In the matched, shuffled
  and observable arms the weighted encoder gradient norm averaged 10%
  of the primary encoder norm before clipping. Mean cosines were .321,
  −.030 and .448. Negative cosines occurred in 20.6%, 56.1% and 17.4%
  of the logged updates. These are 31 correlated observations per fit.
  The detached backbone matched base exactly. The fit grid does not
  identify gradient conflict as a cause of phase drift.
* **Lower energy in the predictions helped the state score.** A
  pilot-informed decomposition on the same cases gave normalized
  predicted power .2913 for base and .2544 for matched. Alignment
  fell from .01818 to .01676. A zero path beat matched on 97.03% of
  whole-window comparisons averaged across seeds and views. Restoring
  the measured initial radius while preserving direction raised matched
  MSE from 1.221 to 1.964. True energy drift rose from 1.766 to 1.855.
  The radius intervention uses a supplied invariant.
* **Structure helped when the model form was known.** The supplied
  rotation had mean absolute frequency error .0698 versus 1.017 for
  matched. On the separate forcing stress test, subtracting and restoring
  the known off-resonance response reduced the rotation model's NRMSE
  from .268 to .0246 and work residual from .0744 to .000306. The two
  views share cases. The correction uses the known forcing and response
  formula. It cannot be credited as learned forced dynamics.

DOP853 and the analytic harmonic references agreed within 7.9 × 10⁻¹².
A separate integral solution check for forcing differed by at most
4.48 × 10⁻¹⁶. The model changes remain experimental. The results do not
justify enabling predictive loss or adding an anti-collapse penalty.

## E · What a geodesic can identify

[Metric study](results/autonomy/metrics/confirm/review/means.csv) ·
[Projection controls](results/autonomy/projection/confirm/means.csv) ·
[Connection, transport and curvature](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md#e--intrinsic-dynamics-connections-and-learned-metrics)

Vectors and covectors carry a base point and transform by a Jacobian
and its inverse transpose. The implementation compares chart changes,
transport, compatibility and zero torsion with analytic cases. The
intrinsic curvature calculation and an independent Gauss-equation check
give zero on both representations of the plane and 1/R² on the round
sphere. The circle checks intrinsic tangent motion. An isotropic free
SO(3) rotor followed those controls. The treatment rejects singular
charts, invalid tangents and ambiguous short transport at a cut locus.
No general rigid-body torque model or indefinite metric is implied.

We trained on one stereographic chart of a sphere of radius 2.5. Each
held-out initial condition also appears on the other chart. A whole
angular speed, including both charts, is the sampling unit. There are
24 ordinary and 24 faster geodesics. Comparison uses 16 steps through
time .8, in common ambient physical coordinates. No chart exits or
numerical failures occurred on the primary overlap. Adaptive and analytic
checks agreed within 2.18 × 10⁻¹², refinement within 2.57 × 10⁻¹¹.

![Stereographic overlap and projection convergence](results/autonomy/figures/geometry.svg)

The positive-definite metric reduced overlap NRMSE from .3208 for
direct chart regression to .1396, paired difference −.1812
[−.2490, −.1242]. The radial conformal prior gave the lowest training-side
learned chart error (.00498) but *increased* overlap error to .1796,
difference +.0401 [.0161, .0715] over the general metric. Adding squared
speed supervision reduced training-side relative metric error from
.8320 to .0283 [difference −.838 to −.765] but gave .5242 on the other
chart. Scaling a metric by a positive constant preserves the unforced
connection. Trajectory agreement cannot recover that scale on its own.

The ambient network with projection scored .0140 on the ordinary
orbits and .0208 on faster ones. In a post-fit control, **zero**
acceleration with the same projection scored .00498 and .0250.
Restoring initial speed after every projection scored .000205 and
.00137. This procedural advantage is explained by the absence of
tangential acceleration along free great circles. Halving the step
approximately halved the first projection error and quartered the
speed-corrected error. The [scalar recurrence](AUTONOMOUS_IDENTIFICATION_FOLLOWUPS.md#e--does-projection-supply-most-of-the-prediction)
provides an independent check. Neither control learned a connection.
The supplied metric with RK4 scored 3.56 × 10⁻⁷ on the overlap.

## F · Finding a verified path

[First search](results/autonomy/search/confirm/review/means.csv) ·
[Longer routes](results/autonomy/routes/confirm/review/means.csv) ·
[By motif](results/autonomy/routes/confirm/review/motifs.csv) ·
[Proof archive](results/autonomy/routes/confirm/review/proofs.json.gz)

The task asks for a particular ordered endpoint with the original
domain preserved. A supplied local rewrite library generates legal
actions. The policy sees the source, goal and admissible candidates.
It cannot declare success. SENTINEL checks every admitted step and
the audit reconstructs its site, rule, domain, obligations and polynomial
identity. The generator separately checked 2,629 constructed witness
steps. The [first-result review](results/autonomy/first.json) replayed
525 distinct proof records across four archives, 3,470 steps. Shared
paths are stored once within each archive. The records also index
unfinished searches.

Both ceilings apply to every policy, 12 expanded states and 16 verification
calls. On the 32 original composite confirmation problems with nine
different first witness moves, edit distance and learned rank succeeded
100%, as did their width-two beams. Greedy rank used 3.26 calls on average
versus 3.31 for edit. Learned value reached 90% [difference −21.27 to
−1.25 points] and its beam 96.875%. Compact, inner, outer and breadth-first
search reached 31.25%, 15.625%, 3.125% and 0%. The main task again had
a ceiling for strong controls. A separate twelve-case deep diagnostic
gave 66.7% for learned rank and 25% for edit. It motivated a fresh test.

| Route group | Rank | Edit | Subtree overlap | Beam rank | Beam edit |
|---|---:|---:|---:|---:|---:|
| Recurring, 3 motifs × 12 problems | 41.67% | 55.56% | 61.11% | 27.78% | 13.89% |
| Different, 8 motifs × 6 problems | 52.08% | 52.08% | 41.67% | 1.25% | 22.92% |

No interval among eight registered longer-route comparisons supported
learned superiority. On different motifs the learned and edit successes
tied, with 10.23 versus 10.10 calls and conditional proof lengths 9.04
versus 8.33. The width-two ranker spent more calls and frequently
exhausted nodes. Unresolved obligations receive no credit. The zero
unsupported and rejected proposals observed for these legal expansions
say little about generated text outside the action library.

![Search success when the budget changes](results/autonomy/figures/proof.svg)

An [exploratory larger budget](results/autonomy/depth/confirm/means.csv)
of 23 states and 24 calls raised different-motif greedy rank success to
65.42% and greedy edit to 81.25%. Both used the original weights and
cases. Neither this budget nor the twelve-case diagnostic replaces a
primary result. A larger and more diverse motif catalog is needed before
making broad claims about transfer in proof search.

## Resource use and audit trail

The [first-pass ledger](results/autonomy/overview/compute.csv) contains
456 fits, 136,800 updates, 2,188,800 case presentations and 114 deliberate
restart tests. Recorded CPU totals are 767.1 seconds for updates, 536.8
for inference and 187.0 for analysis. These counters omit generation,
some validation and order scoring, restarts, supplemental audits and
process startup. Recorded peak process memory in the first study ledger
was 849,534,976 bytes (810 MiB). Disk use for the first outputs was
about 2.1 GiB. Full training remains outside CI.

A [second run](results/autonomy/replay/training.json) in a clean wheel
installation trained all 456 fits without the simulated interruptions.
The eight studies and development order runs took 32 min 25 s wall time
in this Linux environment before the additional height and mechanism
checks. All 1,048 checkpoint tensor digests matched. All 456 best
files and 136 step-240 files matched byte-for-byte. The
[recursive comparison](results/autonomy/replay/restarts.json) of all
456 final files found differences only in elapsed seconds, throughput
and update durations. Optimizer state, RNG, training history and weights
matched. The 498 ordinary prediction jobs and 82 additional height jobs
are distinguished from the 4,726 paired contrasts across both stages.
Repetition here uses the same code and numerical stack. Independent
calculations check particular claims. There has been no external
replication or native Windows validation.

A [third pass](results/autonomy/replay/fresh.json) with newly installed
dependencies included restart tests, core training and height in 35 min
13 s. All 580 prediction digests matched again. The later [sites study](results/autonomy/sites/overview/compute.csv)
added 56 fits, 14 deliberate restarts and 58 prediction jobs. Its
[uninterrupted repeat](results/autonomy/sites/replay.json) took 159 s and
matched all 168 tensor digests and all predictions.

Together the first runs used **512 fits, 153,600 updates, 2,457,600
presentations and 128 deliberate restarts**. Their uninterrupted repeats
matched 1,216 checkpoint tensor digests, 704 complete checkpoint files,
638 prediction digests and 4,870 pairs of metric estimates across pilot
and confirmation. These totals count computational work. They do not
increase the number of independent groups.

## Next discriminating experiments

1. **Selection.** Hold the upward recurrence fixed while varying which
   node states a decoder may read. Train on independently sampled banks
   with balanced inactive subtrees. Score STOP separately from derivative
   correctness. For a semantic test where `x−x` should count as constant,
   define a separate target and withhold cancellation patterns.
2. **Identification.** Choose a second probe state to separate the
   surviving conditional law sets. Compare with random probing under
   equal observation budgets, then perturb the measured states as well
   as forces. Test novel functions that agree at every observed prefix.
3. **Dynamics.** On fresh amplitudes and frequencies, pair the same frozen
   encoder with a learned residual flow, a rate-only rotation and a
   radius-preserving head. Require improved phase with noninferior
   amplitude. Include persistence and zero forecasts at registration.
4. **Geometry.** Withhold new charts and speed bands. Compare a tied
   tensor transformation across the overlap against an unconstrained
   metric and analytical projection on systems with a nonzero tangential
   force. Absolute calibration still needs independent measurements.
5. **Verification.** Learn distances beyond two moves and evaluate on a
   larger held-out motif catalog with deterministic overlap and edit
   controls at several fixed call budgets. Preserve the independently
   replayable edge checks.

General rational grammars, unconstrained mathematical rule induction,
arbitrary physical-law discovery, Lorentzian geometry and client deployment
remain outside the evidence in this branch. The next scientific question
is which supplied structures can be weakened without losing verified
transfer on new groups.
