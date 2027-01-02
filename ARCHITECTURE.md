# Black Star architecture

The experimental [METIS selector](METIS_ARCHITECTURE.md) scores eligible
strategies in one CPU pass before search or physical identification. Its
[qualification](METIS_REPORT.md) leaves verification, NEXUS and all defaults
unchanged. A small decision tree was competitive on both tasks.

The [structure and identification extension](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md)
adds research paths under [blackstar/autonomy](blackstar/autonomy).
AXIOM parses bounded expressions. LOGOS predicts a plan at all operator
occurrences. A typed executor and SENTINEL evaluate different properties
of that plan. NOETHER fits history-conditioned forces. COSMOS measures
the propagation and reconstruction components of trajectory error.
[Local connections](blackstar/geometry/connection.py) preserve the
distinction between changing charts and moving along a path. The
research modules use existing CPU training and checkpoint contracts.
The [small reader](blackstar/autonomy/trace.py) accepts a bounded local
request and a trusted model. The NEXUS service surface is unchanged.

The [opt-in JEPA head](JEPA_ARCHITECTURE.md) shares existing activations
with a causal predictor. It adds a normalized latent loss while training
and discards the teacher and predictor for deployment. Its disabled
path returns the original model. The registered adapters cover COSMOS
latent dynamics, the phase and work models, NOETHER force embeddings
and the unmarked tree reader. SENTINEL checks decoded outputs in a
separate step. NEXUS retains its existing request schemas.

The [compositional research modules](COMPOSITION_ARCHITECTURE.md)
add bounded AXIOM trees and source spans, LOGOS role and tree readers,
NOETHER potentials and conditional force graphs, COSMOS flow and rate
diagnostics, and SENTINEL-checked finite derivations.
[Metric mechanics](blackstar/geometry/riemannian.py) and
[round geometry](blackstar/geometry/round.py) implement local
configuration-dependent metrics and intrinsic reference maps.
The studies reuse the optimizer and checkpoint loop, geometry record
writer and validation controls. These interfaces are local Python
APIs for research. Existing NEXUS operations and schemas are unchanged.

For typed tensors and charts, invariant potentials, phase-aware objectives
and the scope of the geometric checks, see the
[geometric reasoning architecture](GEOMETRY_ARCHITECTURE.md).

For the current inference and physical validation paths, see [Mathematical Transfer](#mathematical-transfer) and the [model cards](MODEL_CARDS.md).

Version 0.2 has two executable paths. The mathematics path learns short answers.
The dynamics path predicts continuous states. Their losses are independent.

## Mathematics

1. [Academy](blackstar/academy.py) enumerates problems and checks the constructed labels with inverse arithmetic, rational substitution or symbolic differentiation. Each row carries a family, prompt, answer, derivation hint and split.
2. [The tokenizer](blackstar/tokenizer.py) preserves exact UTF-8, including whitespace, source code and LaTeX. Its 290 IDs cover four control tokens, 256 bytes and 30 fixed scientific fragments. Each digit has its own token. Byte fallback permits unfamiliar text without implying the model understands it.
3. [Nano](blackstar/nano.py) uses the existing causal token decoder with tied input and output weights. It consumes BOS, prompt, SEP, answer and EOS. Next-token targets cover the answer and EOS only. Right padding cannot affect an earlier prediction under causal attention. The derivation hint is excluded.
4. At evaluation the decoder gets only the prefix through SEP. It generates greedily up to 12 tokens including EOS. Exact text match and symbolic equivalence are recorded separately. Failure to decode or terminate counts against the score.
5. [SENTINEL](blackstar/sentinel.py) interprets a bounded expression grammar using explicit Python AST node checks and constructs exact SymPy expressions. It compares the proposed answer with the reference after generation. No verifier signal enters training.

### Physical quantities

`Dimension` carries seven integer exponents in kg, m, s, A, K, mol, cd order.
`Quantity` carries a rational magnitude in coherent SI units.
`Expression` couples an expression tree with its dimension and conservative complexity bounds.
The supported grammar includes declared symbols, bounded integer literals, unary minus, sums,
products, division by nonzero constants and positive literal powers up to 12.
Use `**` for powers. Calls, floating-point literals, variable denominators and general LaTeX
require other tools. Unsupported input is inconclusive.

```python
from blackstar.sentinel import ENERGY, MASS, VELOCITY, equivalent, same_dimensions

symbols = {"E": ENERGY, "m": MASS, "c": VELOCITY}
assert not same_dimensions("E", "m*c**3", symbols)
assert same_dimensions("E", "2*m*c**2", symbols)
assert not equivalent("2*m*c**2", "m*c**2", symbols)
```

These checks do not establish the validity of a physical law. Nano evaluation treats x as dimensionless.

## Continuous models

[Operators](blackstar/operators.py) extend the original [mechanics](blackstar/mechanics.py),
[fields](blackstar/fields.py) and [causal decoders](blackstar/transformer.py).

| Module | Input and output | Assumptions |
| --- | --- | --- |
| NeuralODE | [B,D] to [B,steps,D] | Autonomous learned derivatives, fixed-step RK4, excludes initial state |
| FourierOperator1d | [B,N,C] to [B,N,K] | Uniform periodic grid, shared low modes, real-valued fields |
| GaussianRegressor | [B,D] to a diagonal normal distribution | Predicts conditional noise, does not quantify uncertainty in weights |
| EnergyModel | [B,D] to [B] | Quadratic tail plus bounded correction, trained by pair ranking with supplied negatives |

The neural ODE has a measured rollout benchmark. The other three have numerical and gradient tests.
Their performance on scientific datasets remains unmeasured.

## Subsystem map

These are scientific responsibilities. Several share a model or a deterministic routine.

| Name | Available in 0.2 | Open work |
| --- | --- | --- |
| AXIOM | Typed expressions and a differentiable equation library | Derivation search and proof checking |
| LOGOS | Tokenizer and Nano short-answer decoder | Scientific text training |
| NOMOS | Oscillator PINN, DeepONet and Fourier operator | Multi-equation field validation |
| NOETHER | Equivariant central forces | Additional groups and learned symmetries |
| COSMOS | Neural ODE and autoregressive state prediction | Latent dynamics |
| ORACLE | Optional physics objectives on continuous predictions | Structured reasoning over proposed laws |
| EMPIRICA | Conditional Gaussian regression | Calibration on measurements |
| SENTINEL | Polynomial equivalence, dimensions and oscillator diagnostics | Assumption tracking and independent numerical checks |
| NEXUS | No learned router yet | Shared representations and a future Polyloquy adapter |

## Dynamics additions in 0.3

All v0.2 interfaces above remain available. Black Star uses shared PyTorch modules.
[Training](blackstar/training.py) takes a fresh model factory, settings and a task
providing metadata, sampling, loss and validation. The factory runs after seeding.
A checkpoint records the Python and PyTorch random states, active accelerator state,
model, optimizer, schedule, validation history and dataset fingerprint. Best weights
are selected by validation loss. The last checkpoint is resumable. Only trusted
local checkpoint paths should be used, even with weights-only loading.

LOGOS uses [a rotary decoder](blackstar/rotary.py). For each pair of query/key
channels j, rotate by position times 10000^(-2j/head_width). A pre-normalized
residual block applies causal attention and a second residual with
W₃(SiLU(W₁h) ⊙ W₂h). RMSNorm uses ε=10⁻⁶. Tied embedding weights map final states
to logits. Cache prefill is causal, followed by single-token queries attending to
all stored keys and the current token. Input [B,T] gives [B,T,290] and optional
[B,T,2] linear outputs. The auxiliary run supervises only the separator position
using the coefficient and degree of the target monomial divided by 100 and 5.
The input vocabulary and byte fallback are unchanged. AXIOM uses explicit
polynomial trees for the [structured control](blackstar/structure.py).

### Model cards for physical components

[Source](blackstar/architectures.py) and [training examples](examples/models.py).
B denotes batch, T time, N nodes or collocation points. Widths, channels and
latent sizes are constructor arguments. The table gives default parameter counts.
Numbers in the final column are held-out RMSEs from one CPU initialization
before and after 100 updates. Compare only within a row. All objectives use
mean squared error unless otherwise stated.

| Component | Mapping, assumptions and objective | Parameters | Before → after |
| --- | --- | ---: | ---: |
| NOMOS FieldPINN | [N,d]→[N,k] smooth independent fields. Autodiff callback computes PDE residuals. Here f″+f, f(0)−1 and f′(0) penalized, compared with cos(t). No sample coupling. | 673 | .873 → .00201 |
| EMPIRICA StateVAE | [B,2]→mean and log variance→[B,2]. Gaussian reparameterization, reconstruction + .001 KL to unit normal. Evaluate posterior mean reconstruction. | 742 | .526 → .108 |
| COSMOS LatentFlow | [B,2]→four latent coordinates→[B,9,2]. Shared RK4 vector field, decoded initial state and eight successors. Latent coordinates need not be physical. | 1194 | .624 → .0503 |
| EMPIRICA BayesianLinear | [B,T,2]→[B,T,2]. Factorized normal affine weights and bias, shared sample per batch, +.0001 KL to unit Gaussian. Mean prediction only, no calibration claim. | 12 | .523 → .299 |
| NOETHER MessageGraph | [B,N,2] with [B,N,N] adjacency→[B,N,2]. Sum Aᵢⱼφ(xᵢ,xⱼ), then node MLP. Complete unit spring graph, target Σⱼ(xⱼ−xᵢ). Permutation equivariant, no enforced rotation symmetry. | 1234 | .288 → .0166 |
| NOMOS Fourier2D | [B,H,W,C]→same. GELU of pointwise plus inverse FFT of modewise channel maps. Real even kernels limit phase shifts. Learn sin(x)cos(y) amplitudes on a 12² periodic grid at heat time .1. | 2217 | .351 → .0116 |
| COSMOS StableSequence | [B,T,2]→same. Zero state, h′=αh+(1−α)Wu, α=sigmoid(−r), affine readout. Teacher-forced prediction, bounded diagonal memory. | 98 | .557 → .111 |
| NEXUS Mixture | [B,T,2]→same. Dense softmax combination of three MLPs for state transitions. No sparse routing or diversity guarantee. | 663 | .574 → .0317 |
| NEXUS Fusion | [B,Q,1] queries and [B,2,2] tagged coordinate readings→[B,Q,2]. Cross-attention and residual, forecast at Q=1 fixed time .1. No missing-sensor trial. | 1202 | .748 → .00476 |
| AXIOM SymbolicNet | [B,2]→[B,1]. Linear terms plus three products of affine forms. Fit energy with .0001 L1 on the extracted homogeneous quadratic matrix. Restricted to degree ≤2. | 24 | .681 → .0497 |
| ORACLE GuidedDecoder | [B,T,2]→successor and [B,T,1] energy. Causal state increments with auxiliary energy MSE. No exact energy guarantee. | 3859 | .584 → .00706 |
| NOETHER SymplecticStep | [B,T,2d]→same. Two half potential kicks around a unit-mass drift. Canonical order (all q, all p). Time reversible for fixed steps. Physical energy may drift. | 320 | .0400 → .000982 |

The common source is the unit oscillator with step .1, 64 random training starts
(amplitudes [.2,1.2), phases [0,2π)) and 32 deterministic test starts
(amplitudes .3–1.1 and phases jπ/16). Each row uses seed 7, full-batch Adam
at .005 and gradient clipping at 1. The graph uses the first four states as synthetic
positions. The field examples use initial q as time or mode amplitude. Training
and test points share the same functional forms. One-step models see true input
states. Their errors say little about long-horizon stability. The fitted quadratic
matrix has diagonal entries .413 and .379 for q and p versus the exact .5, .5.
The nonzero cross term and offset illustrate incomplete identification.

### Local integration

[Registry](blackstar/nexus.py) dispatches versioned problems to explicit handlers.
Requests carry operation, inputs and version. Results carry the subsystem and payload.
Dataclasses cover assumptions, expressions, measurements, physical quantities, states,
simulations, predictions and uncertainty. SENTINEL reports have their own version.
COSMOS returns deterministic dimensionless reference trajectories with initial state
included. LOGOS handlers are registered only when the caller supplies a local
checkpoint. NEXUS does not start a network service or automatically route to learned
experts. JSON transport uses dataclass dictionaries. Handlers validate supported
operations, with no full external schema validator yet.

## 0.4 · Verification

[LocalProvider](blackstar/provider.py) adds explicit [NEXUS v2 schemas](blackstar/schemas.py)
and per-response provenance alongside the historical registry above. Capabilities
report the method category and local availability. A registered neural decoder
is accompanied by a fingerprint of the actual artifact. Only the trusted caller
can choose the checkpoint path.

[SENTINEL v3](blackstar/sentinel_v3) maps allowlisted AST nodes to values,
dimensions and guards. Guards remain visible even when the symbolic value
simplifies. Identity checks, solution-set comparisons, physical balances and
differential checks produce typed evidence. A derivation retains each checked
step and propagates open obligations. The default NEXUS worker exchanges JSON
over pipes. Its limits, supported transformations, numerical semantics and
evidence are detailed in [VERIFICATION.md](VERIFICATION.md).

## Mathematical Transfer

[Model cards](MODEL_CARDS.md) cover parameter counts, explicitly supplied
operations and measured limits. The sections above describe earlier versions.
The current execution paths are as follows.

### Derivative prediction and checking

1. [Exact generation](blackstar/generalization/dataset.py) uses sparse rational
   exponent-to-coefficient maps. [Split commitments](blackstar/generalization/partition.py)
   operate on ordered serialized rows. Only the development rows enter fitting.
   Inputs to the inference module are immutable `Query(prompt, domain)` objects.
2. [Decoder training](blackstar/generalization/decoder.py) maps token IDs [B,T]
   to answer logits [B,T,290]. C predicts two scaled numbers at SEP. D classifies
   prompt tokens with [B,T,5] logits. Token roles identify coefficient, power,
   constant, variable and other. Fixed readout copies the predicted spans.
   Missing or malformed spans yield missing fields. The learned reader has no
   symbolic fallback. The study keeps scored traces after the answer delimiter.
3. [Modular inference](blackstar/generalization/inference.py) passes [B,4]
   operands to a float64 [arithmetic network](blackstar/generalization/arithmetic.py).
   Outputs [B,2] provide product and decremented exponent. The renderer supplies
   syntax. Controls separately replace parsing, arithmetic or the entire solver.
   Learned modules are independently supervised. The experiment evaluates
   their composition without end-to-end fine-tuning.
4. [SENTINEL](blackstar/sentinel_v3) can verify a candidate directly from
   the input. The hybrid tries D, learned arithmetic and supplied arithmetic
   on D's fields in that order. It stops at a verified candidate. In
   [NEXUS](blackstar/provider.py) the caller chooses trusted local checkpoints
   and the verifier runs in an isolated process by default. Both model
   artifacts are identified. A null text with an abstention is a valid response.
5. [Independent grading](blackstar/generalization/grading.py) reads only the
   bounded answer grammar using exact rational operations. It cannot solve
   the original differentiation problem. [Evaluation](blackstar/generalization/evaluate.py)
   stores raw predictions and reports unsupported responses, candidate verification
   and agreement with the target separately. See [partitions](DATASET_CARDS.md).

### Dynamics and uncertainty

The [mechanical study](blackstar/guidance) separates training transitions,
loss weights, [model structure](blackstar/guidance/models.py) and
[reference calculations](blackstar/guidance/reference.py). State [B,2d] uses
q followed by v. Clock [B,1] advances at each rollout step. Known external
terms and kinematic constraints enter specific model paths. The objective
records gradient cosines before projection. Held-system analysis fits a
single conflict coefficient using only the other systems. A separate
phase diagnostic reuses frozen weights without updating them.

[Field learning](blackstar/benchmarks_v2/operator.py) maps [B,N] samples and
[B,1] diffusivity to [B,N] next-step values. The evaluator computes trajectories
at several resolutions. [Calibration](blackstar/benchmarks_v2/calibration.py)
reduces [seeds,B,N] to one nonconformity score per function. A separate
calibration split fixes the interval multiplier. The same multiplier applies
to paired shifts, where the exchangeability guarantee no longer follows.

[Other numerical studies](blackstar/benchmarks_v2) stand alone. Classical
adaptive trajectories, finite differences, spectral propagation and synthetic
measurement fits never call a decoder. A verified differential residual,
a learned trajectory and a reference trajectory are different evidence types.
See [benchmarks](BENCHMARKS.md) and [gradient analysis](DYNAMICS_GUIDANCE.md).

## Academy II · comparing task order

The [research extension](blackstar/academy_ii) reuses
[training.fit](blackstar/training.py), [decoder construction and loss](blackstar/language.py),
the scientific tokenizer and the [existing arithmetic units](blackstar/generalization/arithmetic.py).
The original Academy, Academy v2 and Dynamics transfer APIs remain available.
The new unit of scheduling is a whole homogeneous batch.

1. [Development](blackstar/academy_ii/data.py) constructs train and validation
   rows. [Typed problem reconstruction](blackstar/academy_ii/problems.py)
   maps a restricted prompt to an exact polynomial or scalar target. It
   groups differentiation inputs by that target after variable normalization.
   [The split audit](blackstar/academy_ii/audit.py) uses the full normalized
   expressions and IDs. Only the evaluator combines the development, public
   and independently authored external rows.
2. [Scheduling](blackstar/academy_ii/schedule.py) partitions a frozen integer
   bank [300,16] into four orderings per seed. Each index refers to one of
   480 train prompts. The [decoder task](blackstar/academy_ii/decoders.py)
   gathers input and masked label tensors [16,T]. Transformer logits are
   [16,T,290]. Cross-entropy is averaged over supervised labels per prompt,
   then prompts. A second EOS ends optional training traces. Generation
   retains the outcome of an unsuccessful EOS search. The legacy text API
   keeps its existing output format.
3. [Components](blackstar/academy_ii/components.py) learn five token roles
   in [16,T,5] logits or two scalar outputs from [16,4] real inputs in
   FP32. The numerical heads have independent input streams and parameters.
   They share the update counter and global gradient clip. The operator
   types and assignment to output slots are given. The tagger selects spans,
   and fixed routines copy and format them.
4. The [lock](blackstar/academy_ii/lock.py) checks both training files and
   records last-step tensor digests. The [evaluator](blackstar/academy_ii/evaluate.py)
   checks file hashes before deserialization. The [inference API](blackstar/academy_ii/predictions.py)
   receives prompt strings. It cannot inspect a reference label, group,
   target length or verifier decision. The derivative-only pipelines filter
   requests by prompt prefix.
5. [Response grading](blackstar/academy_ii/metrics.py) reads the immutable
   logs. The [paired analysis](blackstar/academy_ii/analysis.py) uses shared
   resampling frequencies across methods within a stratum. [A separate
   program](blackstar/academy_ii/rounding.py) bounds the arithmetic unit's
   error over finite integer ranges directly from the saved weights.
   [Evidence and limitations](ACADEMY_II_REPORT.md) preserve the first scores.


### Academy II follow-up

The [preregistered study](ACADEMY_FOLLOWUP_PROTOCOL.md) adds a rate
policy to each order. [The design](blackstar/academy_ii/followup/design.py)
reconstructs the 480-row development training catalogue and one [300,16]
integer bank per seed. Whole batches move together. A checkpoint stores
the complete cell name, shared model type, tokenizer version, seed,
settings and data hashes. [The lock](blackstar/academy_ii/followup/lock.py)
rebuilds tasks, checks both saved networks, and verifies all 300 actual
learning rates. Reordering the same batches can change each family's
sum of rates under decay. Constant rates remove this difference.

The [four reader conditions](blackstar/academy_ii/followup/train.py)
share the existing 5-role classifier. Substitution maps selected input
tokens to representatives without changing sequence length. Predicted
roles always copy from the unmodified prompt. This preserves the existing
tokenizer and prevents the classifier from reading values that it must
only locate. [Effective input overlap](blackstar/academy_ii/followup/support.py)
is computed **after** the substitution. The [token audit](blackstar/academy_ii/followup/roles.py)
can detect a misplaced digit even when its numeric value is identical.

The two scalar heads take `[a, n, b, 1]`. Training batches are [16,4]
per operation. The intervention cycles the third coordinate only in the
decrement stream. [Inference](blackstar/academy_ii/followup/inference.py)
uses one [1,4] request for each distinct operand tuple. It saves the
reader-derived inputs and their raw outputs separately from a control
with true operands. The [numerical audit](blackstar/academy_ii/followup/numerics.py)
evaluates the stored binary coefficients as exact fractions to separate
errors in the fitted function from forward arithmetic roundoff.

[Grading](blackstar/academy_ii/followup/score.py) starts only from
immutable predictions. The [factorial comparison](blackstar/academy_ii/followup/factorial.py)
scores copied fields with exact and learned arithmetic, retains abstentions
and records every combination of component and joint correctness.
The [paired estimator](blackstar/academy_ii/followup/analysis.py)
uses shared mathematical-group draws after averaging the fitted seeds.
Raw questions, answers and prediction logs stay outside the checkout.
