# A training-only prediction head for Black Star

[Protocol](JEPA_PROTOCOL.md) · [Module](blackstar/jepa/auxiliary.py) ·
[Training](blackstar/jepa/training.py) · [Diagnostics](blackstar/jepa/diagnostics.py)

### What is shared

A predictor on the side of the observable model uses an existing encoder
(E). A *view* exposes the very same parameter tensors as the parent.
It adds no learned projection to the deployed model. The observable
optimizer still sees every term in its existing objective. No new force,
integrator, energy law or verifier is defined by the head.

1. Compute the ordinary observable loss from the current state or prompt.
2. Encode the current observation independently. For the Markov models
   this is the last observed sample. For each horizon concatenate the
   code, optional known context and the positive step count divided by
   the largest registered training horizon.
3. Independently encode target observations. The future enters only
   this training branch or the offline grader. Forecasts take no targets.
4. After the AdamW update, move the optional frozen target encoder toward
   the updated encoder. Save both, the predictor, optimizer and RNG.
5. Keep only the backbone for ordinary inference. The existing
   [NEXUS provider and schemas](blackstar/provider.py) require no new
   operator or request fields.

The design is inspired by [I-JEPA and V-JEPA](REFERENCES.md#predictive-representations).
Those systems predict masked visual features. Here the targets are later
states or the result of a supplied tree transformation. We use an auxiliary
objective, a small MLP, fixed EMA decay and unit-vector squared distance.
There are no image masks, video encoders or pretrained JEPA weights.

## Loss and gradients

For B independent contexts, H horizons and D latent channels, the predictions
and target arrays have shape `[B,H,D]`. Write `u(v)=v/max(||v||₂,10⁻⁸)`.
With known context c, d the hidden width and τ the normalized lag,

    z = Eθ(x)
    a = W₂ tanh(W₁ [z,c,τ] + b₁) + b₂
    t = stop_gradient(Eθ̄(x_future))
    L_aux = mean over contexts and lags of ||u(a) − u(t)||²
    L = L_BlackStar + λ L_aux
    θ̄_after = ρ θ̄_before + (1−ρ) θ_after

Set ρ to 0.99 for the timed EMA experiments. The stop-only arm always
uses the current online encoder inside a no-gradient region. The head
has `d(D+C+2) + D(d+1)` trainable scalars for C context channels.
The EMA copy has no optimizer gradients. Validation uses only the
observable loss. The registered comparisons all use final weights or
fixed CPU prefixes, independent of best-validation selection.

Above the norm floor and with unit target, distance is 2−2 cos(angle).
For one example the gradient with respect to a is

    2 (I − u(a)u(a)ᵀ) (u(a) − u(t)) / ||a||₂.

Consequently the auxiliary gradient need not reward storing magnitude.
A constant unit prediction against a constant unit target has zero loss.
The all-zero pair also has zero loss. Neither stop-gradient nor averaging
excludes either failure. No extra decorrelation or variance term was added.

A detached predictor has no gradient path to the online encoder. Including
its parameters in a single global gradient clip could still change every
backbone update. The training loop permits the wrapper to clip its two
parameter groups separately, each at the original limit. The recorded
combined gradient norm is the Euclidean combination before clipping.
Sharing initial weights, training examples and optimizer schedule should
then give identical A and D backbone tensors. The sealer checks this.

The observable control C predicts a fixed code. Embed [y,1] using the
first columns of an orthonormal cosine basis, then normalize. In exact
arithmetic the transpose recovers [y,1] up to a common factor, removed
by dividing by the last coordinate. This makes C a supervised future
observation target with the same predictor size. The fixed basis,
normalization and scalar weight affect optimization. It is a particular
non-JEPA control, not an exhaustive comparison of observable objectives.

## Harmonic data flow

H1 keeps the four-step balance objective in
[geometry.dynamics](blackstar/geometry/dynamics.py). Its 24-channel
second tanh activation is a function of (Q,P). In H2 the existing
[LatentFlow](blackstar/architectures.py) encodes (Q,P,κ) into eight
numbers, runs the shared RK4 latent ODE and decodes the trajectory.
The static parameter is observed at the start. The rollout never receives
an updated value from the data. One-step Jacobian and reversibility
screens refer to the map from a newly encoded state through one decoded
step at fixed κ. That map need not compose to the long latent rollout.

H3 exposes the second tanh activation of
[HarmonicRate](blackstar/composition/frequency.py). Its inputs (I,κ) are
constant on a true orbit. For a smooth Hamiltonian H=I f(I,κ), the rate
is f + I ∂f/∂I. The supplied Cartesian rotation carries the initial phase
outside this network. On such an orbit the ideal H3 learning target has
no motion to predict at fixed weights. Reading the phase from the
decoder would therefore be a misleading probe of the learned encoder.

In all three arms arg(Q−iP) advances positively. Probes estimate the
corresponding state-space direction (cos θ,−sin θ). Ridge regression
uses centered training features with population standard deviation
clamped below at 10⁻⁶. For centered X and Y, solve

    (Xᵀ X / B + 0.001 I) W = Xᵀ Y / B.

Add the unpenalized training target mean. Score fixed predictions on
each new panel. The direction score charges the worst chord squared
(4) for an unresolved prediction and counts its quadrant as incorrect.

Effective rank is exp of the entropy of the normalized nonnegative
covariance eigenvalues. The zero-variance convention gives rank zero.
The conditional ratio is mean squared variation within the four phase
views divided by total centered variance. A code with high variance
and low conditional ratio can ignore phase entirely. Probe failures
may also reflect a nonlinear encoding, extrapolation or finite sampling.

### Minimal library use

```python
import torch
from blackstar.architectures import LatentFlow
from blackstar.jepa import Auxiliary, attach

core = LatentFlow(d=2, latent=8)
opt = Auxiliary(weight=0.01)
model = attach(core, lambda m: m.encoder, opt, dim=8, seed=11)
optimizer = torch.optim.AdamW(model.parameters())
x = torch.randn(16, 2)
future = torch.randn(16, 4, 2)  # interface illustration only
optimizer.zero_grad(set_to_none=True)
predicted = model(x, 0.1, 4)
primary = (predicted[:, 1:] - future).square().mean()
tau = torch.tensor([0.25, 0.5, 1.0])
aux = model.loss((x,), tau, (future[:, [0, 1, 3]],))
(primary + opt.weight * aux).backward()
model.clip_gradients(1.0)
optimizer.step()
model.update_target()
plain_state = model.backbone.state_dict()
```

For registered work use the study adapters. A missing config or weight
zero makes `attach` return the original model itself. Skip the auxiliary
calls in that case. Expose only trusted sample-local, deterministic views
that share the parent's parameters and never mix time or batch positions.
A custom encoder remains the caller's responsibility. The wrapper rejects
unshared weights, registered running state, standard dropout and batch
normalization. It cannot prove causality for arbitrary Python code.

## Transfer to other mechanisms

[Registration T](JEPA_TRANSFER_PROTOCOL.md) uses two shared activation
sites in addition to the ordinary balance transition.

* The hybrid Duffing network has a positive quadratic and quartic
  potential plus a bounded correction. The learned embedding is the
  last tanh of that correction at q. Only the predictor also observes
  p. The potential gradients, positive coefficients and kick–drift–kick
  step remain exactly those in PR #6. There is no reason to expect the
  context embedding by itself to distinguish opposite momenta.
* The attractive central graph exposes its existing edge MLP before the
  final readout. The two features are squared separation divided by four
  and the observed exponent α. The predictor adds the dot product of
  relative displacement and relative velocity, squared relative speed,
  the sum of inverse endpoint masses and the edge weight. A Euclidean
  isometry transforms both relative vectors by the same orthogonal
  matrix, preserving both scalars. Interchanging endpoints negates
  both vectors and again preserves both scalars. No learned equivariant
  operation is needed in this head. The physical model still sees the
  graph. A local predictor does not see distant neighbors or the global
  trajectory. Predict one row per active unordered edge and average
  within the graph for estimation. Shuffle entire sequences of graphs,
  retaining edge order within each.

For open systems the drive features come from the original transition's
input function. At time t+k h, the target representation may use the
corresponding clock phase. The context only sees the starting phase. For
unit mass let P denote the external force times velocity. The work screen
uses the supplied trapezoidal approximation to the integral of P. The
cumulative residual is the net change in true mechanical energy less this
work. Report this quantity even for exact trajectories, since approximate
quadrature can leave a nonzero residual. The learned network still uses
the original mean squared local balance penalty.

A useful trajectory exclusion for damping −0.2v follows by setting
u=(v+0.1q)/ω with ω=√0.99. The complex variable q−iu evolves by
multiplication by exp[(-0.1+iω)t]. Thus arg(q−iu)+10ω log|q−iu| is
invariant. Compare modulo π to exclude a common sign flip too. For
driving 0.3 cos(2t), remove the particular solution −0.1 cos(2t) and
its derivative before comparing oscillator radii. For hardening
Duffing, the supplied monotone energy as a function of turning
amplitude suffices. These screens complement the separate group keys
and frozen initial states.

## Predicting expressions

[Registration X](JEPA_COMPOSITION_PROTOCOL.md) uses the exact AXIOM
syntax tree, with number and variable types but no literal or name
identities. The LOGOS reader transmits messages for six rounds and
computes token tags from individual nodes. Its existing operation
classifier sees [root, componentwise max over nonpadding nodes]. The
auxiliary head reuses this 64-dimensional tensor. The online head and
EMA target share neither the route classifier nor the token tagger.
The observable reader retains its original parameter names.

The predictor receives one operation code. D requests an embedding of
the supplied factored derivative, M an embedding after multiplication
by the variable. These are separate operations from the same source.
Neither operation index denotes a duration. The labels are parsed and
padded independently of the source, then sent to the target branch only.
C counts six node types and six oriented edge roles in each target
tree. The same target shape can occur for many different derivatives.
A small latent error therefore cannot establish operand accuracy.

The reader's signed numeric tags and two binary decisions populate a
finite, supplied derivative rule. Exact rendering, the structural parser
control and the final SENTINEL check are separate from representation
learning. The check sees the original polynomial and attempted answer,
never an intermediate hint to the network. A second rational coefficient
comparison is required for a verified success. An offline audit uses
independent forward duals to recheck the calculation.
