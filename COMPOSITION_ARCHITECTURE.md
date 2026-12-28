# Computation, structure and mathematical assumptions

[Protocol](COMPOSITION_PROTOCOL.md) · [Results](COMPOSITION_REPORT.md)

## A · AXIOM trees, LOGOS readers and supplied calculus

`blackstar.composition.expressions.Expr` is an immutable, ordered real
polynomial tree. Leaves are exact rational numbers or lowercase
single-letter names. Internal nodes carry two typed operands. Addition
has two summands, multiplication two factors, subtraction an ordered
minuend and subtrahend, and power an ordered base and positive literal
integer exponent. `operands` exposes these roles. `key()` flattens and
sorts only addition and multiplication. It preserves subtraction and
exponentiation, and does not distribute. `key(abstract=True)` also erases
literal values and names for a structural audit. It deliberately cannot
detect equality of polynomials. Dataset exclusion uses expanded rational
coefficients for that purpose. `rename` uses simultaneous, injective
variable replacement.

`parse` and `locate` use a character gate and a small AST allowlist.
They accept signed integer literals and ratios of literal integers with
a positive denominator. No function calls, attribute access, subscripts,
implied products or variable denominators. Parsing never runs Python
expressions. A number in reduced form has numerator magnitude ≤10⁹ and
denominator ≤10⁶. Exponents range from 1 to 24. Inputs have ≤256 ASCII
characters and ≤192 AST nodes, trees ≤63 nodes and depth ≤14. Cost counts
leaf occurrences with addition across binary operands and multiplication
by the exponent for a power. Cost above 64 is unsupported. The versioned
`axiom-poly-1` JSON codec accepts ≤4,096 ASCII characters, checks all
arities and reconstructs typed nodes. Malformed and unsupported inputs
raise distinct exceptions. A serialized tree can be larger than the
source grammar. Use the JSON codec for programmatic round trips.

```python
from blackstar.composition import Expr, parse

p = parse("x*(3/2)*(x+4)**2")
assert Expr.deserialize(p.serialize()) == p
assert p.rename({"x": "w"}).key() == parse("(3/2)*(w+4)**2*w").key()
```

For the experiment only, each `diff ` prompt is gated to one variable
and at most 64 input IDs. A reader returns one of five tags per token,
including shift s and product m at the control positions. The copy step
uses predicted roles and the original string. The grammar postprocessor
solves a six-permutation assignment on contiguous number spans using
the same masked logits, plus binary masks on the two route positions.
There is no supervised derivative text in those inputs.

The tree arm receives an exact located AST. Its node features contain
operator type only. Six directed adjacency channels separate upward
and downward messages and three slot kinds (commutative, first, second).
Given hidden states `[B,N,32]` and adjacency `[B,6,N,N]` it sums neighboring
states by channel, concatenates them with self, applies a shared affine
map and tanh, then adds a residual and normalizes. Six iterations share
weights. A span map broadcasts leaf logits to tokens. The root and a
masked maximum over all real nodes predict s and m. The classifier sees
neither raw digits nor variable names. Supplying the AST already resolves
operand boundaries. The classifier still must bind those spans and decide
when a rule applies. The exact parser arm supplies those decisions too.

With g defined by the [family table](COMPOSITION_PROTOCOL.md), let
u=v+b for s=1 and u=v otherwise. The supplied derivative of g is
a n u^(n−1). Return it for m=0 and return g+v g′ for m=1. This renderer
requires integer n in [2,24]. A separate control uses the restricted
SENTINEL input parser and SymPy differentiation. All equivalent-answer
scores use the existing independent rational polynomial grader. For a
second calculation, [an audit](examples/regrade_algebra.py) propagates
dual pairs (value, derivative) across the input tree, checking the source,
the label and candidate answers at d+1 distinct rational points where d
bounds the polynomial degree. Within this polynomial grammar the zero
bound on distinct roots proves identity. This argument never licenses
cancelling a possible pole.

### Arithmetic

For x=[a,n,b,1] the reused NMU produces ∏ᵢ(1+wᵢ(xᵢ−1)) and the NAU
produces ∑ᵢwᵢxᵢ. For omitted inputs substitute 1 and 0 respectively.
There are four trainable scalars in each fit, with fewer effective
columns in the restricted controls. A gate of one passes a multiplicand
through, a gate of zero omits it. Decrement needs weights (0,1,0,−1).
The units supply multiplicative and additive structure. Gates and signs
come from supervision. The input lacks the answer and any product feature.
Supplying an explicit product is restricted to the named regression control.
Fitted coefficients are stored as their exact FP32 values. Evaluating the
same expression as fractions isolates rounding of operations from error
in the learned map. Integer output uses nearest with ties to even. At
exactly half a unit the target's parity matters.

## B · NOETHER and COSMOS

All systems use dimensionless canonical (q,p) coordinates. Graph tensors
use `q,p[B,n,2]`, symmetric edge weights `[B,n,n]` with zero diagonal,
masses `[B,n,1]`, and α `[B,1]`. Clocks use `[B,2]`. Output paths include
time zero. Accuracy and drift means exclude time zero. Maps use binary64.
A learned scalar differentiated by autograd needs a gradient tape even
during testing. Use ordinary evaluation or `torch.no_grad()` for these
maps. Inference mode disables the gradients they require.

### Coercivity and confinement

The target is the autonomous unit-mass hardening oscillator. Write

$$
H(q,p)=p^2/2 + V(q), \qquad
V(q)=a q^2/2 + b q^4/4 + R(q).
$$

Assume finite real weights, a≥0, b≥b₀>0, and a locally Lipschitz
gradient for V. For each learned coefficient use softplus plus 0.02.
The tail arm sets a=0 and b=1 exactly. The correction R has two tanh
layers and a linear output without bias. If w is the last row then
|R|≤C=∑|wᵢ| everywhere. The polynomial arm sets C=0. Hence V grows to
+∞ and its sublevels are compact. For the classical flow q̇=p, ṗ=−V′,
dH/dt=p(−V′)+V′p=0. At energy E,

$$
 |q| \le [4(E+C)/b]^{1/4},\qquad |p| \le [2(E+C)]^{1/2}.
$$

A finite initial condition remains in a compact phase-space set.
Local existence and uniqueness plus continuation on that compact set
give a global bounded trajectory in both time directions. The same
argument would require a lower bound on kinetic energy controlling p
in other coordinates. External driving or time-dependent weights break
this energy argument. Real-arithmetic coercivity gives no discrete
stability or floating-point enclosure. The reported envelope is an
estimate. A sufficiently large kick can exceed it.

A bounded tanh potential, even with the two extra bounded features,
has no such tail. That fact alone cannot certify escape at a particular
energy. The [existing SENTINEL test](blackstar/geometry/confinement.py)
covers the forward ray using rational outward enclosures. If the lower
bound on E exceeds every upper bound on V along that ray by more than
1/2, |p|>1 everywhere ahead. Its sign cannot change, and global existence
follows from bounded V and finite energy. This proves escape in the
initial direction. Otherwise it abstains. The [witness audit](blackstar/composition/witness.py)
also reconstructs the tanh derivative in NumPy and checks timestep
refinement separately.

### Harmonic phases

In normalized canonical coordinates I=(Q²+P²)/2. For H(I,k),
Hamilton's equations yield (Q̇,Ṗ)=Hᵢ(P,−Q). The phase of Q−iP therefore
advances at ω=∂H/∂I. The energy model H=I f(I,k) supplies the anchor
H(0,k)=0 and has ω=f+I∂f/∂I. Low error on H over a narrow interval
does not bound this derivative outside that interval.

The map multiplies Q−iP by exp(i h ω). It preserves I for every finite
real ω and is symplectic for differentiable ω(I,k) with fixed context.
In action and angle it fixes I and adds a function of I to the angle,
preserving the area form. At the origin the Cartesian formula extends
smoothly for the registered models, although the phase itself is undefined.
Direct rates also define a Hamiltonian by integrating in I. We do not
attribute an independently learned energy prediction to those arms.
Phase losses use unit chord squared 2−2 cos(Δθ). Winding estimates need
resolved increments. A full turn can alias, so neither the chord nor
winding replaces direct rate error. The analytic reference rotates at
√k, and Duffing uses the existing elliptic solution checked against
adaptive integration.

### Graph forces and what symmetry guarantees

Write sᵢⱼ=‖qⱼ−qᵢ‖². Each undirected edge has fixed weight wᵢⱼ≥0. The
known energy per edge is w[0.1s + 0.4 A(s)] with A′(s)=(1+s)^−α,
A(0)=0. Thus A(s)=((1+s)^(1−α)−1)/(1−α) for α≠1 and log(1+s) at 1.
Near α=1 the code uses a series in (1−α) log(1+s) to retain the limit
and its first derivative. For the separate exponential law,
A(s)=(1−exp(−αs))/α. Differentiation gives the stated attractive force.
These equations supply labels and known-law controls only.

The three invariant-input heads use learned embeddings of (s/4,α)
aggregated with edge weights and divided by n−1. The readout sees
the pair and both endpoint summaries. Let cᵢⱼ be its signed output
times the edge weight.

* Directed uses ∑ⱼ cᵢⱼ(qⱼ−qᵢ). The pair displacement transforms as a
  vector. Scalar features are invariant to translation, orthogonal
  transformations and consistent relabeling. Directed coefficients
  need not be reciprocal.
* Symmetric replaces c by (c+cᵀ)/2. Pairwise opposite central forces
  then cancel in both total force and torque. Dependence on other edges
  generally spoils symmetry of the force Jacobian.
* Potential differentiates ∑ᵢⱼ sᵢⱼ cᵢⱼ/4 through **all** dependencies.
  The invariant energy gives zero net force and torque by infinitesimal
  translations and rotations. The Jacobian of the force is a negative
  Hessian. A signed coefficient can still make the potential unbounded
  below on a large-scale ray.

The conservative kick is a momentum shear with symmetric derivative.
Drift uses the positive diagonal inverse masses. Their symmetric
composition is symplectic. Every position-only kick in this composition
is reversible under momentum flip, including nonconservative learned
ones. Reversibility alone proves neither symplecticity nor correctness.
Conservation statements here require isolated autonomous systems, fixed
edges and no external momentum or torque.

For paired laws with identical inputs and any one predicted path z,
the triangle inequality gives
(RMSE(z,a)+RMSE(z,b))/2 ≥ RMSE(a,b)/2. This uses the same coordinates
and normalization by the **number** of entries. Dividing each error
by a different target amplitude would invalidate that bound.


## C · Metric mechanics and round geometry

[Local implementation](blackstar/geometry/riemannian.py) ·
[Round manifolds](blackstar/geometry/round.py) ·
[Tests](tests/test_metric_mechanics.py)

Use a fixed regular chart, a coordinate column q and velocity v=q̇,
both shape `[d]`. Components are real and unbatched, d=1,2,3. A local
metric is a trusted differentiable field of symmetric positive definite
`[d,d]` matrices, and V a scalar. Both are time-independent. Take unit
mass, or include mass in g. For a general metric

$$
 L=\tfrac12 g_{ij}v^iv^j-V,\quad
 p_i=g_{ij}v^j,\quad
 H=\tfrac12 p_i g^{ij}p_j+V .
$$

Momentum is a covector. Under q′=f(q) with Jacobian T, v′=Tv and
p=Tᵀp′. Differentiating p and taking the coordinate derivative of L gives

$$
 g_{i\ell}a^\ell +(\partial_k g_{ij})v^kv^j
 = \tfrac12(\partial_i g_{jk})v^jv^k -\partial_i V.
$$

Symmetrize the second term in j,k and raise i by solving a linear system.
With `dg[i,j,k]` equal to ∂ₖgᵢⱼ and `gamma[i,j,k]` equal to Γⁱⱼₖ,

$$
 \Gamma^i_{jk} =
 \tfrac12 g^{i\ell}(\partial_j g_{\ell k}+\partial_k g_{\ell j}
 -\partial_\ell g_{jk}),\qquad
 a^i=-\Gamma^i_{jk}v^jv^k-g^{ij}\partial_j V.
$$

A constant mass drops the entire connection term. In general H mixes
q and p, so an ordinary separable kick–drift–kick step is inappropriate.
`MetricMechanics.step` is local RK4 in (q,v). Every stage checks the chart,
and there is no claim of exact symplecticity. It rejects a nonpositive
spectrum or λ_min/λ_max ≤√ε, where ε is the dtype machine epsilon. Field
derivatives use PyTorch autograd. The caller must supply smooth fields
with the graph intact, even when a returned value happens to be constant.
No field comes from an executable user string.

* On the polar plane g=diag(1,r²), r>0, φ∈(−π,π). The only nonzero
  symbols are Γʳφφ=−r and Γᵠrφ=Γᵠφr=1/r. For V=0 this reproduces
  Cartesian straight lines.
* On the round sphere, θ is colatitude in (0,π), φ is longitude in
  (−π,π), g=R² diag(1,sin²θ). Then Γᶿφφ=−sin θ cos θ and
  Γᵠθφ=Γᵠφθ=cot θ. On the rotor, angle lies in (−π,π), g=R²
  and Γ vanishes. Angles are in radians.
* Two opposing frames cover S¹. Three cyclic right-handed frames
  place the seam and poles in different locations on S². If J and J′
  are the ambient embedding Jacobians on an overlap,
  T=(J′ᵀJ′)⁻¹J′ᵀJ. The tests check both the derivative of the transition
  and g=Tᵀg′T. A chart may refuse a near-pole point that another accepts.
  The atlas experiment selects a patch before each local step. Arbitrary
  large steps across a seam require event handling outside this pilot.

For ‖x‖=R and x·v=0, the tangent projector is I−xxᵀ/R².
The force-free geodesic has constant speed and acceleration
−‖v‖²x/R². Let ω=‖v‖/R. The exact time-h solution is

$$
 x_h = \cos(\omega h)x + h\,\mathrm{sinc}(\omega h)v,\qquad
 v_h = \cos(\omega h)v-h\omega^2\,\mathrm{sinc}(\omega h)x ,
$$

where sinc(z)=sin(z)/z and sinc(0)=1. A series in (ωh)² gives a smooth
zero-speed limit. `exp(x,u)` uses h=1 and a tangent based exactly at x.
A tangent at a different point must be transported or recomputed first.
The shortest distance is 2R atan2(‖x−y‖,‖x+y‖). For a unique shortest
arc, `log` scales the tangent projection of y−x to this length.
At antipodes there is no unique shortest direction. The code refuses
logarithms for ‖x+y‖/R≤8√ε. The distance remains defined and the
forward exponential can traverse the cut locus.

The projection comparator normalizes x+h v, then orthogonally projects v
into the new tangent plane. Its angle is atan(hω), and speed is multiplied
by 1/√(1+h²ω²). Thus after j such steps speed is exactly
‖v₀‖/√(1+j h²ω₀²) in real arithmetic. Rescaling to the known speed
prevents this loss but leaves angle lag ωh−atan(ωh) per step.

## D · AXIOM–LOGOS–SENTINEL derivations

A [search state](blackstar/composition/derivations.py) stores its exact
ordered tree and the indices of admitted edges connecting it to the
source. A candidate consists of a supplied rule, a binary child address
from the root, and the changed tree. Search enumerates the legal changes
before asking for an order. The optional ranker returns one finite scalar
per candidate. Its inputs are typed local features. No result string can
be inserted by the ranker.

For each actual attempt we recompute the listed change at that site
and ask SENTINEL v3 to prove a whole-expression identity on the declared
domain. An equality report cannot verify the provenance of a rule. A
legal rule also cannot bypass a rejected or conditional report. Only
verified steps without open obligations enter the search. The assumption
context is fixed for the entire path. The grammar accepts one dimensionless
real symbol with optional positivity or nonzero restriction. No rule
divides by a variable. Input size is at most 25 tree nodes with cost
at most 16 and rendered length ≤192. Square is the only supported power.
The underlying parser and verifier may impose tighter bounds.

A goal expression has no sum under multiplication, no unevaluated
constant subexpressions, no removable neutral or absorbing factor, no
identical subtraction, and no unresolved compound square. There is no
requirement to combine like terms or sort a polynomial. Successful paths
are connected sequences of identities satisfying this syntactic predicate.
An already normal input returns UNCHANGED. An empty frontier or exhausted
budget returns INCONCLUSIVE with the outstanding goal. All rejected edges
retain their reports. Malformed syntax, unsupported expressions and a
refuted claim remain distinct.

```python
from blackstar.composition.derivations import Limits, search

trial = search("(x+7)*(16+3)", "compact", Limits(9, 12), assumption="positive")
assert trial.outcome == "VERIFIED"
assert all(trial.attempts[i].accepted for i in trial.path)
evidence = trial.record()
```

This in-process interface is for local, trusted research inputs. Continue
to use the isolated NEXUS verifier for external requests. No RPC,
capability or deployment contract has changed.

## E · Disentangling location and context

In [the locality experiment](blackstar/composition/locality_tasks.py)
the expression contains exactly one power. The parser supplies its
identity. The global readout concatenates the root embedding with the
featurewise maximum over the real nodes after message passing. The
focus readout substitutes the embedding of the power for the root.
It preserves all edges, their roles and the global maximum. The
implementation swaps the two node indices, permutes both adjacency
axes and reverses that permutation on token spans. The encoder has
no node-index features. In real arithmetic a simultaneous relabeling
therefore leaves its messages unchanged.

The subtree readout reparses just the power, including its base and
exponent. This changes both its messages and its pool. Both localized
variants share their weights with a full-tree pass. Only the binary
decision at the start of the instruction (is the offset inside the
power?) comes from the extra pass. All copied fields and the outer
factor decision use the original pass. These logits agree across
variants for fixed weights. Their fitted values can differ since the
two losses update the same encoder. An advantage for either localized
model depends on the supplied anchor. A difference between the two
would test the further restriction of its context.

## F · Sign of the central force

[The new heads](blackstar/composition/restoring_tasks.py) share B's
weighted messages. For an undirected edge of weight w>0, let u be the
mean of the two scalar readouts before multiplication by w. For no
edge set c=0. Otherwise the pair force on i is c(qⱼ−qᵢ), with c/w set
to u, u+0.6, max(u,0), or

    f(u) = 0.01 + log(1 + exp(b + λu))
    b = log(exp(0.59) − 1),    λ = 1 / (1 − exp(−0.59)).

Then f(0)=0.6 and f′(0)=λ sigmoid(b)=1. Offset and positive therefore
agree through first order at zero. They do not give identical outputs
for arbitrary initial logits. Positive supplies a floor, sign and
nonlinearity. Clipping uses exactly the signed model's fitted tensors
and directly removes every repulsive component without retraining.

Pair antisymmetry and collinearity cancel total force and torque.
Combining the two ends of each edge gives the position-force virial

    Σᵢ qᵢ · Fᵢ = − Σᵢ<ⱼ cᵢⱼ ‖qᵢ−qⱼ‖².

It is translation invariant because the net force vanishes. One
negative coefficient need not make this sum positive. Nonnegative
coefficients rule out a positive sum in real arithmetic. They do not
make the field conservative. A coefficient depends on other edges,
so the force Jacobian can be asymmetric. Also the second derivative of
half the mass-weighted squared radius in the center-of-mass frame
adds **twice the internal kinetic energy** to this virial. The sign
bound alone establishes neither shrinking radius nor confinement.
It would be a poor assumption for a repulsive core or a
spring with nonzero rest length in compression. No sign test is
assigned to MessageGraph, which emits node forces directly.
