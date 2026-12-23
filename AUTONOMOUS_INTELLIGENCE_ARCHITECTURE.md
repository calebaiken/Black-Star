# From a local decision to a scientific claim

This branch adds [opt-in research modules](blackstar/autonomy) to Black Star
0.5.0. They use the local Python interfaces. No service, tokenizer revision,
NEXUS operation or default auxiliary loss is introduced. A prediction is
distinct from a checked claim. Every research component has an explicit
input boundary.

| Path | Learned from training examples | Supplied to the model or procedure | Held back for grading |
|---|---|---|---|
| AXIOM and LOGOS programs | Multiple addresses, rules, ordered child dependencies | Typed tree, all candidate sites, structural labels during fitting, derivative formulas in the executor | Target plan and exact derivative |
| Small | Next answer token | Prompt, training answers, inherited tokenizer, scope gate | Answer and every structural annotation |
| NOETHER and COSMOS fields | History encoding and conditional force, coefficients or potential | Observation times, measured states and forces, graph data, queries, appropriate numerical update | Generating parameters, class, true query force and subsequent trajectory |
| H2 signals | Encoder, autonomous flow and decoder, sometimes an auxiliary head | Current normalized state, stiffness, time step, future training states | Future observations at evaluation, including states for offline representation diagnostics |
| Local geometry | Ambient or chart acceleration, or a positive metric field | Sphere embedding, radius and training accelerations, squared speeds only for calibration | Metric, curvature and geodesic |
| AXIOM proof search | Action score or truncated distance | Both ordered endpoints, rule graph, domain, budgets, development costs | Handwritten witness, shortest-cost teacher labels on training instances only |

The [protocol](AUTONOMOUS_INTELLIGENCE_PROTOCOL.md) defines the grid and
statistical comparisons. Oracle and intervention arms expose additional
inputs explicitly. See the [report](AUTONOMOUS_INTELLIGENCE_REPORT.md)
for measured outcomes and failures.

## A–B · Differentiating a tree

[calculus.py](blackstar/autonomy/calculus.py) accepts the bounded
[AXIOM polynomial language](blackstar/composition/expressions.py).
There is one independent real variable. The only new division form is
an outer quotient `P(x)/x` with an explicit nonzero real domain. The
original hole at zero survives even if it is removable. The parser
walks syntax. It never evaluates generated source. Nodes carry exact
rational literals and positive bounded integral powers. Repeated
occurrences are separate sites even when equal as subtrees.

For each binary occurrence in preorder, predict an expansion bit,
one of five rules and two derivative-dependency bits. Leaves have known
derivatives 0 and 1. An active child must contain the independent
variable syntactically. This is a task label, not a test of semantic
nonconstancy. For example `x-x` has two active children and zero derivative.
Selection means a sum, difference or product uses both derivative
edges, or a power needs the derivative of a compound base. This is
multi-label node selection. There is no instruction to pick a single
winner.

For `x**3*(x+2)**4 + 5*(x-1)**2`, the exact structural control selects
the root sum, the product of two active factors, and the two compound
powers. The remaining sites still require rule and operand decisions.
The executor uses supplied algebra

\[
D(u\pm v)=D u\pm D v,\quad
D(uv)=v D u+u D v,\quad
D(u^n)=n u^{n-1}D u,\quad
D(P/x)=(x DP-P)/x^2 .
\]

The proposed edges determine which derivatives enter. A missing power
expansion can treat a compound base like a simple variable. It can
produce an incorrect answer or an accidental equality, for instance
when the base derivative is one. A rule of the wrong type or an
inconsistent number of active edges triggers abstention. The executor
does not infer a replacement plan. Dimensionless, sparse Laurent maps
use exact fractions and bounded output length and coefficients.
The coefficient grader and SENTINEL both have to accept the result.
An exact string match, full-plan match, equivalent derivative and verified
derivative are separate metrics. Scope probes retain malformed, domain,
unsupported and missing-assumption outcomes.

### Learned selection

[pointers.py](blackstar/autonomy/pointers.py) reuses the PR #6
`TreeReader` embedding, six-channel directed adjacency and recurrent
message function. The input has padded node kinds `[B,N]`, edge matrices
`[B,6,N,N]` and a table `[B,M,3]` of every binary site and its ordered
children. Padding has index zero. Numeric magnitudes and variable names
are absent. With width 32, each round aggregates six typed neighbor
sums, concatenates the current state, and applies a linear map, tanh,
residual addition and layer normalization. For the local pointer each
node emits seven logits. Gather one expansion and five rule logits at
the parent and one dependency logit at each child. Train on unpadded
sites with an equal-weight mean of binary selection loss, categorical rule
loss and the average of the two binary edge losses.

* The global control adapts the original root plus max-pool readout to
  multiple sites by combining it with raw node kind. Two occurrences of
  one kind necessarily have the same expansion prediction. This is an
  architectural limitation of this control. The
  [exploratory capacity bound](examples/bound_autonomy_pool.py) relaxes
  its weights to an arbitrary table per input. A complete plan requires
  expansion and rule labels to agree for all sites of each kind, and
  derivative bits to agree for all incoming edges of each child kind.
  For an equivalent answer there are at most 2⁶ such edge tables and
  two power expansion choices. Any valid STOP has both edges off and
  can be replaced by its typed operation with zero result. At every
  non-power operator the two edge bits determine expansion. Discard
  inconsistent assignments. Executing the remaining tables over exact
  rationals gives a per-input upper bound even before rendering and
  verification. This argument concerns the adapted head, not all uses
  of a pooled representation.
* Attention adds one masked within-tree attention update. Iteration
  reinjects tentative logits and a pooled summary after three rounds,
  then runs three more rounds with shared weights.
* The oracle embeds true expansion markers and uses them in its answer.
  Separate offline interventions replace fields after ordinary inference.
  Neither is admissible as an autonomous score.
* Small uses the inherited causal decoder with cross-entropy only on
  answer tokens and EOS. The model receives no tree edges or rule library.
  It is matched on cases and optimizer steps. Token counts, rates,
  parameters, effective priors and compute differ.

[The generator](blackstar/autonomy/programs_data.py) swaps a simple
and a compound power between the product and the sum of the same tree
for each joint exposure. A structural guard also flattens products
before rejecting forbidden adjacencies in strict training. A matched
layout or repeated canonical target is disallowed across groups.
[The independent audit](examples/audit_autonomy_groups.py) uses
forward-mode dual arithmetic on 27 distinct nonzero integers. Over
the audited exponent range −2 to 24, multiplying a difference by x²
gives a polynomial of degree at most 26. The point checks are therefore
decisive for these bounded Laurent maps. Domain restrictions are checked
separately. No such conclusion extends to arbitrary functions.

### Counterfactual decisions across tree depths

[The reach comparison](blackstar/autonomy/reach.py) gives the same
pointer either six or ten rounds. A second model learns a scalar
message at each occurrence. At iteration j it maps node kind and
the sum of its children's previous messages through a shared MLP
and sigmoid. The initial incoming sum is zero. The final parent
decision uses local kind, immediate child kinds and the previous
incoming sum. Dependency predictions for each child also supervise
the scalar channel. Supplied adjacency limits communication, and
the direction from children to parents is fixed. The model receives
no true dependency flag as input.

After r rounds the parent classifier can only use node kinds at
distance at most r. The induction starts with the kind at one
site. Each update uses previous states on immediate neighbors.
Two distant partners exchange a literal and a variable at depth
seven, so every six-round classifier used here has identical root
evidence. Each partner needs the opposite expansion flag. Strict
pair accuracy at that root must be zero. The children's predicted
bindings can have a longer reach from the root's perspective.
An explicit consistency intervention tests whether conjoining
those predicted bits would help. It supplies logic and is scored
apart from learned selection.

### Giving a pooled reader an address

The [separate occurrence study](AUTONOMOUS_OCCURRENCE_PROTOCOL.md)
asks how much of the first result follows from tied decisions. For kind
embedding \(e_i\), final tree state \(h_i\), mask-aware pooled vector
\(g=W[h_1;\max_i h_i]+b\) and fixed position code \(c_i\), the four
readouts share a trainable map

\[
  r_i = V\tanh(e_i+g+\alpha c_i+\beta h_i)+a.
\]

The original pooled head has \(\alpha=\beta=0\). The indexed and
ordered arms set only \(\alpha=1\), and the context arm sets both
coefficients to one. Only ordered and context add the code to each kind
embedding **before** the six message rounds. Expansion and rule logits
come from the parent row. Operand logits come from the two child rows.

For a nonpadding index \(1\le i\le63\) and channel \(1\le j\le32\),
\(c_{ij}=\tfrac12(-1)^{\mathrm{popcount}(i\,\&\,j)}\). The channels
1, 2, 4, 8, 16 and 32 read the six individual bits. Thus the code is
injective on the supported positions. It conveys neither a relevant-site
tag nor a dependency label. At the original head two equal kinds have
identical rule logits within one expression. With the code they can
differ, though the global vector still has to explain all occurrences.
Preorder can change under commutation. The test keeps those views coupled.

[The weighted upward control](blackstar/autonomy/sites.py) minimizes
the same mean of address, rule and edge losses with just the rule term
replaced by \(-\sum_i w_i\log p_i(y_i)/\sum_i w_i\), where
\(w_i=4\) for STOP and 1 otherwise. The sum runs over valid operator
sites in that minibatch. The predictions do not see labels at inference.
Multiplying one class weight changes the optimization trajectory and
relative gradient scale. It does not change the canonical program or
the verifier. A constant subtree with a redundant instruction still
counts against the structural target, even if its derivative vanishes.

## C · Identifying a conditional force field

[The observable episode](blackstar/autonomy/fields.py) consists of nine
snapshots, twelve shared off-trajectory probes and, for graphs, a symmetric
adjacency matrix and positive masses. Everything is dimensionless. For a
clock the history tensor is `[B,9,3]` in the order position, velocity,
measured force. For graphs it is `[B,9,N,6]` in the order two positions,
two canonical momenta and two force components per node. Query states
are `(q,v,t)` or the entire planar configuration. No model receives a law
name or coefficient label. The free integration always begins at the
last observed state. In the initial-only comparisons this state starts
the integration **after** estimation, so only the probe-force task
has a first-frame indistinguishability bound.

Fix a query and let Y be its force in a uniformly chosen member of a
set of observational twins. Any deterministic function of their shared
measurements gives the same estimate a. Writing μ for their mean force,

\[
\mathbb E\|Y-a\|^2=\mathbb E\|Y-\mu\|^2+\|\mu-a\|^2.
\]

The first term, averaged over probes and components, is an empirical MSE
floor for single-frame methods. It is not a lower bound on rollout error
or on a differently normalized average. The generator makes the first
frame bitwise identical within a set, including the shared noise on
that frame. Its audit records the rounding correction. Cluster both
pairs on the same graph together. Initial state, topology, masses,
probe queries and base link lengths would otherwise be counted twice.

### What is learned

At fixed history a two-hidden-layer network produces twelve context
features. The graph context uses four explicitly invariant summaries
per snapshot. For weighted adjacency A, define
\(s_{ij}=\|q_i-q_j\|^2\), \(S=\sum_{ij}A_{ij}s_{ij}\).
Use \(S/\sum_{ij}A_{ij}\), the virial ratio
\(u=-2\sum_i(q_i-\bar q)\cdot F_i/S\), \(4(u-u_0)\) and the mean
squared velocity component. For central pair forces this ratio is
the weighted mean radial coefficient with weights proportional to
\(A_{ij}s_{ij}\). This is a strong supplied statistic. Aggregate
features can conceal interaction details. The initial-only control
repeats the first snapshot before any feature computation.

The direct model maps context and the two ordered raw positions to
a vector message on each edge. It is permutation compatible and need
not respect translations, rotations or action–reaction. The equivariant
model multiplies the displacement by a scalar network of context and s.
The graph potential model sums scalar edge energies, then obtains
forces by the negative gradient, holding context fixed. Both central
variants imply zero net force and torque in exact arithmetic for these
closed graphs. No such claim is made for bodies with external forces.
A position-only clock potential cannot encode general velocity damping
or explicit time dependence. The corresponding hybrid has extra
velocity and forcing channels.

### What is supplied

The linear controls and learned coefficient heads share the library

\[
F_\text{clock}=-kq-bq^3-\gamma v+d\cos(1.75t),\qquad
F_i=\sum_j A_{ij}\big[a+b s_{ij}+c/(1+s_{ij})\big](q_j-q_i).
\]

The clock's conservative potential is \(kq^2/2+bq^4/4\). The graph
potential per unit edge weight is
\(a s/2+b s^2/4+c\log(1+s)/2\), counted once per edge. Its derivative
with respect to s is half the radial coefficient. A bounded hybrid
adds \(0.2\tanh h\) per scalar energy. This preserves any coercive
growth already present in the fitted backbone for a fixed finite
graph. No sign constraint in the learned head enforces such growth.
A translation-invariant potential on all positions cannot confine
the center of mass. The softening target with k positive and b negative
has a local barrier at \(|q|=\sqrt{-k/b}\), height \(-k^2/(4b)\).
The initial energy is below it. Observing a finite trajectory stay in
that well does not establish global confinement.

[Sparse fitting](blackstar/autonomy/identification.py) constructs the
dictionary on the measured prefix only. Enumerate the specified one-
and two-column supports, solve by truncated SVD and rank by force RMSE
plus the tiny size penalty. The compatibility gate checks the signs,
full dictionary rank and an absolute residual tolerance. It deliberately
abstains when the full dictionary is singular even if one restricted
support is viable. Prediction still uses the best available coefficients.
Independent off-history errors, known-family membership and coefficient
agreement are required for the stronger corroboration statistic.
Full column rank rules out linear ambiguity *within* the supplied
dictionary on noiseless rows. It says nothing about unknown functions
that coincide on those rows. A nearest-support class from a neural
field is a descriptive projection.

[Integration](blackstar/autonomy/rollout.py) uses RK4 for the clock
and the inherited kick–drift–kick step for graphs. A separable fixed
potential gives a symplectic update. Freezing a fitted history code
matters for that statement. The finite-difference defect tests the
conditional one-step Jacobian only. For clocks compare the change
in true mechanical energy with the integral of
\(v(-\gamma v+d\cos(1.75t))\) along the predicted path. Keep learned
balance separate. Unseen quintic, saturating and Gaussian terms are
available to the independent generator and privileged numerical control.
Model predictions are frozen before the privileged control receives
coefficients. The second implementation checks query forces against
complex-step derivatives of scalar energies, adding external forces
explicitly.

### Measured force scale and response

[Response](blackstar/autonomy/response.py) holds all trainable tensors
fixed in shape. For undirected edges, the contribution of one link to
\(\sum_i (q_i-\bar q)\cdot F_i\) is \(-w_{ij}s_{ij}g(s_{ij})\).
Thus minus twice this sum divided by the **ordered** sum of \(w_{ij}s_{ij}\)
extracts a weighted mean radial coefficient. On equal-length links it
recovers \(g_0\) exactly for a noiseless central field. This statistic
requires force measurements. It does not infer time evolution from
positions alone. The scaling ablation divides the virial channels
by \(d=\max(0.01,|g_0|)\) and multiplies the output by d. Independent
weighting of squared physical residuals by \((0.1/d)^2\) approximates
relative emphasis. It never uses the unknown test force norm.

For \(h=(1,s_0,1/(1+s_0))\) project a proposed coefficient vector
\(b\) to \(b+(g_0-h^\top b)h/(h^\top h)\). Two independent directions
remain. The projection anchors a measured value without identifying
the shape. The trend condition additionally supplies the regularized
affine regression described in the
[follow-up registration](AUTONOMOUS_IDENTIFICATION_FOLLOWUPS.md).
Its response direction \(Z=B_1-s_0 B_0\) vanishes at the initial
configuration. It comes from the net forces for two known basis columns.
For \(g(s)=a+bs\), measured \(F-g_0 B_0=bZ\), so the zero-ridge ratio
recovers b whenever \(Z\ne0\). No such inference is guaranteed for a
screened or Gaussian interaction. The fixed finite ridge, noise and
collinearity all affect the estimate. Both the prior and its potential
failure modes are explicit.

For first-frame twins, write the target forces on identical queries
as \(m\pm f\) and the predictions as \(n\pm p\). The average squared
error is \(\|m-n\|^2+\|f-p\|^2\). Any method returning the same
prediction for both has \(p=0\) and error at least \(\|f\|^2\).
With a nonzero difference the within-pair skill is
\(1-\|f-p\|^2/\|f\|^2\), maximized at one. An opposite difference
\(p=-f\) gives −3 even at zero common error. This statistic can be
very negative when the distinguishing signal is weak. Report it
alongside absolute error and relative error on each episode.

## D · What does the latent trajectory retain?

[SignalTask](blackstar/autonomy/signals.py) uses the original H2 encoder,
RK4 latent flow and decoder in causal order. The observation is
\(x=(Q,P,\kappa)\) with positive known stiffness. In scaled canonical
coordinates \(\dot Q=\omega P,\ \dot P=-\omega Q+u(t)\) with
\(\omega=\sqrt\kappa\). The start is measured. A free rollout never
re-encodes later observations. The default base continues to minimize
the mean observable squared error including the initial reconstruction
and the observed stiffness. The optional predictive head consumes
only the initial code and normalized lag. Its training targets use
either a stopped exponential average of the encoder or the inherited
fixed observable embedding. A detached control trains the head on
detached inputs. Its final **backbone** must match base bit for bit.

Let \(g,h\) be the primary and auxiliary gradients on the shared
encoder. The matched multiplier is zero for a zero auxiliary norm
and otherwise \(\min(100,0.1\|g\|/\|h\|)\), treated as constant for
the update. This equalizes the auxiliary pressure on a specific
parameter block before clipping. It does not match directions,
AdamW updates, total gradient, training time or label count. The
propagation arm applies the normalized squared chord loss directly
to the deployed RK4 codes, with stopped online targets. Extra
reconstruction uses the observed *training* future for a second
autoencoding term. It is absent at inference. The frequency control
supplies an exact phase rotation with a learned scalar speed.

For the forced stress test \(u=A\cos(\nu t)-B\sin(\nu t)\),
\(\nu=2.3\). Since \(\ddot Q+\kappa Q=\omega u\), a particular
solution off resonance is
\(Q_p=\omega u/(\kappa-\nu^2),\ P_p=\dot u/(\kappa-\nu^2)\).
The corrected view subtracts this response at entry and restores
it at each output. It requires the formula and known exogenous
inputs. Work rate is \(\omega Pu\) for energy
\(\omega(Q^2+P^2)/2\). The numerical check integrates work along
predictions, and the analytic reference is checked against DOP853.

[Readability](blackstar/autonomy/readability.py) is an offline check.
The direct numerical inverse minimizes encoder residual from a common
training-mean start using the analytic MLP Jacobian and a damped local
linear solve. Recovery is judged in input space. A small code residual
alone is insufficient. The encoder's smallest Jacobian singular value
and the decoder's physical two-row condition number are local quantities.
The probe, inverse and decoder never repair a prediction in scoring.

Given truth \(y\), offline reconstruction \(r=D(E(y,\kappa))\) on the
two physical coordinates, and forecast \(f\), the normalized squared
error splits exactly as

\[
\frac{\|f-y\|^2}{\|y\|^2}=
\frac{\|r-y\|^2+\|f-r\|^2+2\langle r-y,f-r\rangle}{\|y\|^2}.
\]

Use the same coordinates and times in every term, excluding time
zero. For a corrected view, reconstruct the free part and restore
the known response. The cross term may be negative. The propagation
term passes through the decoder and is not a pure error in latent
space. For a separate code-space measure compare squared chord error
with keeping the initial code fixed. Report missing skill when the
persistence denominator is unresolved. None of these diagnostics
asserts global invertibility, identifiability or calibrated confidence.

## E · Intrinsic dynamics, connections and learned metrics

The [new local objects](blackstar/geometry/connection.py) carry a
regular coordinate chart and a base point. Component operations
require the same coordinates and chart. For embeddings X and Y
representing the same point, the change of components is
\(J=(D Y^\top D Y)^{-1}D Y^\top D X\). It solves \(D Y J=D X\)
on the common tangent space. The vector transformation \(v'=Jv\)
and covector transformation \(\alpha'=J^{-T}\alpha\) preserve
\(\alpha^\top v\). A metric satisfies \(g=J^\top g'J\).
Changing base points is a different operation requiring a path.

Use \(q^i\) in a coordinate basis, velocities \(v^i\), positive
definite g, and store its derivative as \([i,j,k]=\partial_k g_{ij}\).
For the [mechanics implementation](blackstar/geometry/riemannian.py),

\[
L=\tfrac12 g_{ij}v^iv^j-V,\quad p_i=g_{ij}v^j,\qquad
\dot p_i=g_{ij}a^j+\partial_k g_{ij}v^kv^j.
\]

Equate the last expression to
\(\tfrac12\partial_i g_{jk}v^jv^k-\partial_i V\), symmetrize the
velocity product and solve one metric system. This gives

\[
\Gamma^i_{jk}=\tfrac12g^{i\ell}(\partial_jg_{\ell k}+
\partial_k g_{\ell j}-\partial_\ell g_{jk}),\qquad
a^i=-\Gamma^i_{jk}v^jv^k-g^{ij}\partial_jV .
\]

For \(A^i{}_j=\Gamma^i_{jk}X^k\), covariant differentiation adds
\(AW\) to a vector's directional derivative and subtracts \(A^\top\alpha\)
from a covector's. Parallel transport sets this derivative to zero.
Compare fixed-step RK4 along a **straight coordinate segment** with
exact transport only for paths that coincide or are path independent.
The exact short round geodesic transports an embedded tangent w at
x to \(w-2(w\cdot y)(x+y)/\|x+y\|^2\) at y. Reflection through the
bisector gives this map. Reject the antipodal cut locus.

The Riemann tensor convention uses \(R(\partial_k,\partial_l)\partial_j\)
with derivative terms \(\partial_k\Gamma^i_{jl}-\partial_l\Gamma^i_{jk}\)
and product terms
\(\Gamma^i_{km}\Gamma^m_{jl}-\Gamma^i_{lm}\Gamma^m_{jk}\).
In two dimensions \(K=g_{1i}R^i{}_{212}/\det g\) (one-based indices).
A separate [bounded SENTINEL check](blackstar/geometry/surface.py)
uses the Gauss equation \(\det II/\det I\) in three fixed surface
embeddings. Cartesian and polar planes have zero second fundamental
form. For a sphere, \(II=\pm I/R\), hence \(K=1/R^2\). Local tests
also check metric compatibility and zero torsion. These are checks of
specified smooth fields in regular charts, with no general curvature
solver for arbitrary strings.

On [SO(3)](blackstar/geometry/rotor.py) restrict to a free isotropic
rotor with the bi-invariant metric. In radians, use body coordinates
\(\dot R=R\widehat\omega\) with constant angular velocity and
\(\widehat\omega x=\omega\times x\). The geodesic is
\(R_0\exp(t\widehat\omega)\). The connection of left-invariant fields
is half the bracket, so a parallel field's body components evolve by
\(\exp(-t\widehat\omega/2)\). Principal logarithms reject the
near-π sign ambiguity. The distance can still be π. This is a bounded
mathematical control with no learned inertia.

### Chart transfer study

[Stereographic charts](blackstar/autonomy/stereo.py) have signs
\(\sigma=\pm1\) and \(s=q^\top q\). Their embedding is
\(X_\sigma=R(2q,\sigma(1-s))/(1+s)\). Direct differentiation gives
\(g=(2R/(1+s))^2 I\), the transition \(q'=q/s\) and
\(\ddot q=(4(q\cdot u)u-2\|u\|^2q)/(1+s)\) for \(u=\dot q\).
The angular rate is measured in radians per time unit. The generic
network gives a lower triangular L with softplus diagonal, then
\(g_\theta=LL^\top+10^{-4}I\). The conformal network gives a single
positive scale from s. Positivity alone does not fix poor conditioning
or enforce the transition law. Use differentiable metric solves
with independent rows, second derivatives for curvature, and RK4
for the nonseparable coordinate dynamics. Training losses compare
**ambient** accelerations using \(D X\,\ddot q+D^2 X[u,u]\).
Projection of the ambient prediction enforces position and tangency
constraints only.

For free geodesics \(g\mapsto c g,\ c>0\) leaves every connection
coefficient unchanged. Curvature scales by \(1/c\). The reported
one-point rescaling supplies the pole metric trace, while the
calibrated network receives additional training speed information.
Anisotropy and the behavior away from observed paths need not be
identified even with an absolute scale measurement. Both chart views
are scored from one physical initial condition.

## F · Goal-directed proof search

The [state](blackstar/autonomy/routing.py) contains an ordered AXIOM
term, optionally over the one independent variable, and a path of
verified attempt indices. The task supplies a target tree and an
immutable domain. A visited set records accepted states. The
[move generator](blackstar/autonomy/rewrites.py) enumerates a bounded
neighborhood with rule names and occurrence addresses, including the
inherited library, commutation, reassociation, collecting a square and
extracting common factors. Cancelling an explicit divisor requires
a factor at the root and a retained nonzero or positive assumption.
Changing the expression does not discharge that assumption. A caller
cannot award an edge by providing an arbitrary equivalent expression.

Each expansion counts even if every candidate has already been visited.
The search orders new candidates across the current layer and verifies
one at a time, stopping at the beam width, proof or budget. Breadth
first has no width cap beyond the common budgets. Deterministic edit
cost counts unequal aligned root labels, unmatched descendants and
divisor mismatch. This is a heuristic for an ordered tree and need not
equal the graph distance. Equal scores preserve enumeration order.

[Training](blackstar/autonomy/search.py) uses development successors.
For each, enumerate paths of length at most two to get
\(c=\min(3,\text{syntactic distance to goal})\), with unreachable
cases assigned 3. No shortest-path assumption is made beyond two.
Use a value MLP on successor and goal features with candidate-averaged
squared error, or a rank MLP also given the current state and move
with softmax cross-entropy against uniform mass on all minimum-cost
moves. Features include supplied tree overlap, mismatch, sizes, root
operators and counts. Pad only for batching and exclude padding from
both objectives. Neither model provides an identity test or access to
the test witness.

Each accepted transition passes provenance, a separate SENTINEL
identity and an empty-obligation check. Each successful path must
finish at the requested ordered tree.
[Replay](blackstar/autonomy/search_score.py) reconstructs the legal
edges from the source, verifies the original step and report hashes
and independently checks coefficients against the target. The proof
archive shares identical proofs by digest and keeps a complete index,
including inconclusive searches and termination reasons. A competing
search that fails to reach a proven identity is a planning failure.
It does not disprove the identity.

### Motifs, deterministic overlap and depth

The [routes generator](blackstar/autonomy/routes_data.py) wraps a long
proof and a short proof in a fresh common expression. Its label is a
witness, an upper bound on the shortest path. A scheduled transition
can alter either subproblem. The [overlap control](blackstar/autonomy/routes_score.py)
counts unmatched **occurrences** on both sides after subtracting
common subtrees as a multiset. It uses the candidate–goal features
available to the value network. Its score is \(128 U+D\) for unmatched
count U and ordered mismatch D. The bounded size of both trees keeps D
below 128. This implements lexicographic priority. Recurring and new
witness motifs have separate panels. An entire long motif is the
resampling unit. The secondary `_cases` panels condition on this
specific set of motifs and resample identities inside each.

A fully occupied width-two search consumes \(1+2(d-1)\) expansions to
finish the transitions to depth d. Twelve expansions cannot complete
that schedule through depth seven. Smaller frontiers and shorter
solutions are possible. The [budget check](examples/contrast_autonomy_depth.py)
therefore re-runs the same policies and actual verification calls at
23 expansions and 24 calls. Report consumed counts, recoveries and
lost successes. Never treat additional budget as a change of search
quality at the original budget.

## When does an upward recurrence suffice?

The [traversal](blackstar/autonomy/traversal.py) accepts a typed
occurrence tree. It discards names and numeric values for selection.
Write \(e_i\) for its node-kind one-hot vector of length seven,
\(C_i\) for its two children or the empty set and set \(m_i^0=0\).
The exact forward definitions at the decision step are

\[
s_i^r=\sum_{j\in C_i}m_j^r,\qquad
m_i^{r+1}=\sigma\big(f_\theta(e_i,s_i^r)\big),\qquad
d_i^r=g_\theta\left(e_i,\sum_{j\in C_i} e_j,s_i^r\right).
\]

Here f has one scalar output and g has six outputs. Both MLPs have two
tanh hidden layers of width 54. At a binary occurrence the expansion
bit is the strict positivity of the first g logit. The remaining five
select a rule by argmax. For each ordered child, the sign of its
own f logit at the final incoming sum decides whether to use that
derivative. Subtraction keeps the operand order for execution even
though swapping children preserves the expansion decision and opcode.

Leaves have a constant message after one evaluation. If every child
of a height-h subtree has stabilized by update h, the parent message
stabilizes by h+1 and its decisions use final child messages by h.
This proves equivalence in exact arithmetic between enough synchronous
rounds and an increasing-height traversal. A packed sweep visits each
occurrence once for f and each internal node once for g. It gathers
ordered child logits for the edge decisions. Its longest dependency
path is bounded by tree height. The sparse child indices and dense
six-channel comparison graph are compiled from the same preorder.
The graph extends to the inherited 63-node, 14-level AXIOM limit
independently of the smaller prompt decoder. [Tests](tests/test_autonomy_traversal.py)
check channel equality on the common domain and stabilized logits on
untrained networks. The [height transfer](blackstar/autonomy/height_score.py)
checks actual FP32 decisions after training, on fresh pairs at
distances 11–13.

### A sufficient decision property for a stored network

Label each occurrence by its kind and a **proof-only** bit indicating
variable occurrence. There are ten possible classes. Two leaves have
fixed bits and four operators each admit both bits. For powers the
exponent is a positive integer literal. Let \(I_c\) enclose the
stabilized message for class c. Require all of the following locally.

1. Each leaf output lies in its own interval. For every legal parent and
   pair of child types a,b, the output for every input in \(I_a+I_b\)
   lies in the parent's interval. Induction then gives inclusion at
   every complete subtree.
2. All binding logits have the correct strict sign. For binary arithmetic
   the expansion bit must be true exactly when both children contain
   the variable. For powers it must be true exactly for a compound,
   variable-dependent base.
3. The lower bound of at least one admissible rule must exceed **every**
   upper bound of the other, inadmissible rules. On active expressions
   only the typed operator is admissible. For a canonical plan the only
   admissible instruction on a constant subtree is stop. For correct
   execution the typed operator is also allowed there. Its two inactive
   derivative inputs force a zero output, including the unbound power
   case in [the executor](blackstar/autonomy/calculus.py).

By structural induction, conditions 1–3 under the relaxed criterion
give the exact derivative with the **supplied** leaf derivatives and
rules. The base case is constant or variable. A discarded derivative
is zero. For a compound power, a required inner derivative propagates
through the supplied factor \(n u^{n-1}\). For a literal power of the
variable the implicit inner derivative is one. A wrapper \(P/x\)
requires \(x\ne0\) and applies the supplied quotient formula.
Cancellation does not erase that restriction. Syntactic dependence
can remain true when an algebraic derivative vanishes. The stronger
canonical criterion still distinguishes stop from redundant work.

[The first calculation](blackstar/autonomy/enclosure.py) propagates
height-dependent hulls, with endpoints in units of \(2^{-40}\).
Every finite FP32 coefficient is an integer multiple of \(2^{-149}\).
The affine endpoint sums are integer operations followed by floor
and ceiling. For the sigmoid, enclose the correctly rounded decimal
exponential between its immediate decimal neighbors, use monotonicity
and exact rational endpoint divisions, and express tanh through the
sigmoid. Handle the remote tails using \(e>2\). Where sufficient
margins remain unresolved, split the scalar sum, up to 16 intervals.
A negative interval margin alone is inconclusive. The [witness check](examples/check_autonomy_enclosures.py)
requires concrete inputs and checks the discrete ideal decisions.

[The second calculation](examples/review_autonomy_regions.py) treats
the previous message boxes only as candidates. Expand both sides
by 0.00005. Use directed 72-digit arithmetic and enumerate both
leaves, \(3\cdot10^2\) ordered binary inputs and ten power bases.
For \(0\le t<64\), \(N=2^{42}\), the inequalities for
\(\log(1+u)\le u\) and \(\log(1-u)\le-u\) give

\[
(1-t/N)^N\ \le\ e^{-t}\ \le\ (1+t/N)^{-N}.
\]

Repeated squaring evaluates the two bounds. For \(t\ge64\) use
\(e^{-t}<2^{-64}\), and for negative arguments use sigmoid symmetry.
Test the whole parent sum interval first. A sufficient enclosure there
covers all 16 subintervals. Otherwise check the subintervals separately
with overlapping outward-rounded boundaries. In addition to the ideal
test, permit absolute errors up to \(10^{-6}\) on the incoming sum,
each affine result, each tanh and each sigmoid, with exact kind counts.
These bounds are hypotheses on arithmetic. They have **not** been
proved for a particular matrix library. Neither calculation asserts
correct lexical parsing, finite output capacity, verifier completeness
or correctness of truncated messages on a taller input.

## Conditional uncertainty over graph supports

The [compatibility check](blackstar/autonomy/compatibility.py) asks a
different question from sparse selection. Apply it to m net force
components with a fixed three-column design X and independent
\(N(0,\sigma^2)\) measurement errors within one episode. For an
orthonormal three-frame Q containing the columns of X, project onto Q
and its orthogonal complement. The test requires

\[
\min_{\beta\in C}\|Q^\top(y-X\beta)\|^2
  \le \sigma^2\chi^2_{3,.975},\qquad
\|(I-QQ^\top)y\|^2\le \sigma^2\chi^2_{m-3,.975}.
\]

For the true in-family mean the projected residual before minimization
has the corresponding chi-squared law after division by the variance.
A union bound gives at least 95% inclusion per episode and prefix under
the stated assumptions in exact arithmetic. It gives no joint coverage
promise across episode families or repeated time prefixes. QR supplies
the full frame even for rank-deficient data. Numerical rank is reported
separately. In the noiseless calculation use whole-vector RMS tolerance
\(10^{-8}\). The simple rays admit a clipped projection. For the
two-generator core cone compare both faces with a feasible least-squares
interior solution. Nearly collinear designs deserve particular caution.

The closed sign constraints include a negative constant force
coefficient on the boundary of the core family. Consequently a true
push can be compatible with two families even with arbitrarily precise
measurements. This is a deliberate ambiguity. An empty set rejects the
specified library only under the measurement assumptions. These tests
use observed net forces and exact positions. Errors in measured
positions would change the statistical problem.

## Inspection and replay boundaries

The [portable reader](blackstar/autonomy/portable.py) builds architectures
and expected tensor digests from trusted source records. The optional
weight archive holds only fixed-size little-endian arrays in state-dict
order. Its entries cannot specify Python classes or tensor shapes.
A full training restart requires the original trusted local training
checkpoint. The [trace](blackstar/autonomy/trace.py) keeps the learned
instructions, supplied operations, original domain, answer and
SENTINEL verdict separate. Local inspection does not use a target
derivative. The [public benchmark grader](blackstar/autonomy/programs_score.py)
additionally requires agreement with an independent coefficient map.
These experimental paths do not extend the public NEXUS contract.
