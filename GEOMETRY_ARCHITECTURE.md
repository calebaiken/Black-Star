# Geometric reasoning · architecture

[Preregistered questions](GEOMETRIC_REASONING_PROTOCOL.md) ·
[Configuration](configs/geometry.json) · [Split commitments](results/geometry/design/index.json)

This track adds bounded local geometry, two force networks and a family of
phase-space experiments. The concepts below follow the [subsystem map](ARCHITECTURE.md).
Everything runs on CPU. Package and NEXUS versions stay unchanged.

| Subsystem | New capability | What the answer depends on |
| --- | --- | --- |
| AXIOM | [Typed components](blackstar/geometry/tensors.py), [charts](blackstar/geometry/charts.py) | Declared basis, variance and local domain |
| NOETHER | [Euclidean actions](blackstar/geometry/actions.py), [particles](blackstar/geometry/particles.py), [graphs](blackstar/geometry/graphs.py) | Explicit group representation, invariant inputs and, in one model, scalar energy |
| COSMOS | [Transition adapters](blackstar/geometry/dynamics.py), [phase](blackstar/geometry/phase.py), [canonical maps](blackstar/geometry/maps.py) | Given state convention, learned fields, known integration rules and optional external forcing |
| SENTINEL | [Exact metric checks](blackstar/geometry/verification.py) and screened [balance reports](blackstar/sentinel_v3/physical.py) | Assumptions, symbolic pullback or numerical evidence, unresolved obligations |

## AXIOM and SENTINEL

`Components` holds one unbatched real scalar or tensor at a point, rank
zero to four. A vector has one up slot, a covector one down. The basis
and dimension must agree for contraction. A contraction pairs one up with
one down. Lower an index with the metric before taking an inner product.
The library checks the basis family, shape, precision and device. The caller
is responsible for identifying the same base point and tangent space.
There is no implicit parallel transport.

For a square coordinate Jacobian `J = dx'/dx`, a vector maps to `Jv`, a
covector to `J⁻ᵀw` and a metric to `J⁻ᵀgJ⁻¹`. Every paired Jacobian and
inverse transpose cancels in a contraction. For a parameterization into a
possibly higher-dimensional space, the induced metric is `JᵀgJ`. An
immersion of the sphere has a rectangular Jacobian. It has no two-sided
inverse. Jacobians with smallest singular value at or below 64 machine
epsilons times the larger of one and the largest singular value are rejected.

| Chart | Open domain used for derivatives | Induced metric |
| --- | --- | --- |
| Cartesian plane | Finite real x,y | Identity |
| Polar plane | r > 0, −π < φ < π | diag(1,r²) |
| Round sphere | Radius R > 0, colatitude 0 < θ < π, −π < φ < π | R² diag(1,sin² θ) |

The numerical charts guard the poles, origin and angle cut by 64 machine
epsilons. Sphere radii in [10⁻⁶,10⁶] are supported. Angles are radians.
The tangent algebra and rigid motions also handle three Cartesian axes.
These are FP32/64 PyTorch operations, differentiable in regular interiors.
The exact checker uses a **finite** vocabulary of candidates and internally
constructed SymPy parameterizations. It differentiates the embedding,
forms its Gram matrix and simplifies the difference. A rejected inverse
metric or missing radius factor gets an exact witness. A foreign chart or
unbound formula returns `UNSUPPORTED`. This local API consumes no model code
or external JSON. NEXUS v2 retains its existing isolated verification path.

```python
import torch
from blackstar.geometry import Chart, Components, verify_metric

u = torch.tensor([2.0, 0.3], dtype=torch.float64)
chart = Chart("polar")
v = Components.vector(torch.tensor([1.0, 2.0], dtype=u.dtype), "polar")
squared_length = chart.metric(u).contract(v).contract(v)
assert squared_length.value.item() == 17.0
assert verify_metric("sphere", "round").outcome.value == "VERIFIED"
assert verify_metric("sphere", "inverse_round").outcome.value == "CONTRADICTED"
```

## NOETHER

Coordinates and momenta have shape `[batch,n,d]`, positive masses
`[batch,n,1]` and symmetric, nonnegative weights `[batch,n,n]` with
zero diagonal. Here 2 ≤ n ≤ 8 and d is 2 or 3. The training study uses
d=2 and complete graphs with unit weights. New layers also accept typed
inputs on weighted graphs. Mass enters the drift through p/m. Node index
relabeling permutes both ends of each edge and every node attribute.
An orthogonal Q followed by a translation t acts on positions by Qq+t,
on momenta and constant force sources by Q, and leaves scalar attributes
unchanged. Only free boundaries are supported. A fixed external field
can break a symmetry. A rotated field defines a covariant *family* of
problems. A fixed-field invariance claim would require a separate check.
With external sources the isolated-system balance check requests explicit
exchanges. Torque and angular momentum in the plane are signed pseudoscalars.

Use `batch.advance(field, h)` for a `Particles` object with a weighted graph
or an external force. The field receives positions and the full weight
matrix at both kicks. The external force is constant in the declared
Cartesian frame. Transform the batch before evaluating a new frame.
Keep the scalar edge weights fixed during differentiation. The packed
study helpers for scores and adaptive references reject nonplanar,
externally sourced and non-unit graphs. Their state layout is specific
to the registered planar comparison.

### Two heads with identical scalar networks

Let `dᵢⱼ = qⱼ − qᵢ`, `sᵢⱼ = |dᵢⱼ|²/4`. The scalar network forms
`hᵢ = Σⱼ Aᵢⱼ φ(sᵢⱼ)/(n−1)` and
`wᵢⱼ = Aᵢⱼ ψ(sᵢⱼ,hᵢ,hⱼ)`. Both φ and ψ are two-hidden-layer tanh MLPs
of width 24. There are six local scalar channels. Each head has 1,759
parameters. A seed fixes the same initial functions for both.

* **EquivariantGraph** returns `Fᵢ = Σⱼ wᵢⱼ dᵢⱼ`. Distances and scalar
  channels are invariant, so displacements and outputs transform together.
  Ordered neighborhood arguments allow `wᵢⱼ ≠ wⱼᵢ`. Total force, torque
  and a symmetric force Jacobian do not follow from this construction.
* **ConservativeGraph** returns `−∇U` for
  `U = ½ Σᵢⱼ wᵢⱼ |dᵢⱼ|²`. Relabeling just permutes the sum. Translation
  invariance differentiated along a common shift implies zero net force.
  Rotation invariance differentiated along an infinitesimal rotation gives
  zero total torque. Orthogonality makes the gradient transform as a
  Cartesian vector. Autograd includes the derivatives of local features
  and weights. The optimizer differentiates through this gradient.

For a position-only kick, `p' = p + h F(q)`, the lower-left block of
the Jacobian is `h ∂F/∂q`. Symplecticity requires that block to be
symmetric. A smooth negative potential gradient supplies this condition.
Both kicks and the kinetic drift are then symplectic. Each central or
torque-balanced kick preserves angular momentum about the fixed origin.
Drift by p/m adds no torque. The palindromic sequence is reversible for
**any** deterministic position force. This explains why reversibility
alone is weak evidence. Finite time steps can still change the true and
learned Hamiltonians.

| Comparison | Supplied structure and main limitation |
| --- | --- |
| MLP | Existing smooth MLP over eight padded planar slots with occupancy, width 40. Two slots never train. |
| Augmented MLP | Same initialization, one replacement group action per batch. No extra labels. |
| MessageGraph | Existing shared messages and symmetric aggregation respect permutations. Cartesian axes enter the MLP. |
| PairwiseForce | Existing shared radial function times each displacement gives equal and opposite central pairs. An implicit pair potential exists. The model has no explicit energy output. |
| New heads | Fixed distance representation and graph aggregation. Only one explicitly learns an energy. |

All predictors see the same force labels. No learned force gets the true
coefficients as input. The integrator, masses, ordering of coordinates
and definition of the evaluation law are supplied. The graph study
measures force learning followed by numerical integration.

## COSMOS

All transitions use `[batch,2]` in dimensionless (q,v), with unit physical
mass so p=v. Inputs to the driven residual network include cos(2t), sin(2t).
The experiment reuses [Transition](blackstar/guidance/models.py),
[HamiltonianNet and MechanicalLagrangian](blackstar/mechanics.py) and
[SymplecticStep](blackstar/architectures.py). The latent-flow and polynomial
architectures are unchanged. Their latent coordinates and polynomial
terms have no declared tangent transformation in this experiment.

| Family | What is learned | Supplied operations |
| --- | --- | --- |
| data, balance, phase | Residual increment | Addition to the state, four-step rollout. Balance adds true energy and work. Phase adds radial and direction losses. |
| Hamiltonian | Scalar H(q,p) | Canonical gradient and RK4 |
| Lagrangian | V(q), positive constant scalar mass | Kinetic form, Euler–Lagrange reduction and RK4 |
| symplectic, symplectic_phase | V(q) | Unit mass, two half kicks and a drift. Open cases receive exact source impulses. |
| action, action_phase | Scalar `H(I)=I f(I)` | Harmonic action, angular Hamilton equation, exact rotation at the learned speed |

In the last pair, `I=(q²+p²)/2` and
`(q',p') = cos(α)(q,p) + sin(α)(p,−q)`, `α=h H'(I)`. Radius is constant.
In (I,θ) this is a shear and hence canonical. It extends continuously
through zero without computing an angle. If `H'=0`, the identity map
conserves the true harmonic energy and can have arbitrarily poor phase.
This is a useful negative control for scientific interpretation.
Use ordinary autograd or `torch.no_grad()` for gradient-based models.
PyTorch inference mode disables the needed gradient tape.

The unit chord measures circular displacement without a branch cut.
The [older phase diagnostic](blackstar/guidance/phase.py) decomposes
coordinate MSE into `(r−s)²/2` and `rs ||u−v||²/2`. We retain those two
terms and separately report `||u−v||²`. Phase winding is screened for
missing directions and large observed steps. The four-step objective
uses available unit directions. The [protocol](GEOMETRIC_REASONING_PROTOCOL.md)
fixes the missing-angle penalty at evaluation. For nonlinear oscillators
the polar angle need not advance uniformly. For damped or driven motion,
energy change must be interpreted alongside signed work. Only the
autonomous closed systems receive the canonical map checks.

## SENTINEL check for a failure of confinement

The [escape checker](blackstar/geometry/confinement.py) is an exploratory
addition after both stages were scored. It concerns the **continuous**
Hamiltonian `H=p²/2+V(q)` on the real line. Its only potential family
is two affine tanh layers followed by an unbiased linear readout. The
checker accepts local CPU binary64 state tensors with hidden width at most
24. It checks shapes and bounds coefficients and initial values by 64 in
magnitude. Weights and initial data denote exact binary fractions.

Let `d=sign(p₀)`. The checker bounds the initial energy from below and
the potential over the full ray `q=q₀+d s` for `s≥0` from above. If
`E_lower − V_upper > 1/2` everywhere, conservation gives `|p|>1`. By
continuity p cannot switch signs. Therefore the trajectory never leaves
that ray and `d(q(t)−q₀)>t` for t>0. Smoothness gives local existence.
The globally bounded potential bounds the speed at any fixed energy and
ensures global existence. This is sufficient to prove escape. Failure to
enclose the whole ray returns `INCONCLUSIVE` and conveys no evidence for
confinement. It says nothing about exact energy conservation of a numerical
step or stability of another model.

* Compactify the ray by `s=u/(1−u)` for `0≤u<1`. Bisect failed intervals
  to depth 16, with a limit of 512 examined boxes. In the final half-line
  use the first affine layer's monotonicity and the appropriate tanh limit
  at infinity. Zero coefficients give constants. Propagate intervals
  with signed linear bounds through each remaining layer.
* Use odd symmetry and, for x≥8, `1−2/2¹⁶ < tanh(x) < 1`. Otherwise
  truncate a nonnegative argument downward to 32 fractional bits.
  On [0,1] the degree-10 Taylor polynomial for exp has remainder in
  `[0,2/11!]` by a geometric bound. Apply it to the truncated x divided
  by 8 and raise both rational endpoints to power 16. The increasing
  function `(E−1)/(E+1)` then bounds tanh. Round outward and add one
  grid unit on the right for the input truncation since `|tanh′|≤1`.
* The [independent check](examples/audit_duffing_escape.py) additionally
  compares initial energy in the **true** quartic potential with its value
  at rest at |q|=1.8, using rational arithmetic. A separate NumPy derivative
  drives step refinement and DOP853. Those integrations provide empirical
  checks. The escape proof does not use their numerical accuracy.
