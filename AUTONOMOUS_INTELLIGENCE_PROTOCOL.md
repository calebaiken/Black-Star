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
