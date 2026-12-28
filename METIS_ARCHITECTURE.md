# METIS · deciding which strategy to try

[Protocol](METIS_PROTOCOL.md) · [Measurements](METIS_REPORT.md) · [Reproduction](METIS_REPRODUCTION.md)

![Selection and checking](results/metis/qualification/confirmation/architecture.svg)

METIS is a local, opt-in policy over existing solvers. It does one forward pass,
then attempts at most one strategy. A high probability cannot certify a proof or a
physical law. No tokenizer, public request type, NEXUS registry, verifier, historical
policy or default training objective changed.

## Repository boundaries

The [starting refs](results/metis/bases.txt) form a linear chain. The discovery tip
contains [composition](COMPOSITION_ARCHITECTURE.md), [JEPA](JEPA_ARCHITECTURE.md),
[autonomy](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md) and [discovery](DISCOVERY_ARCHITECTURE.md).
The established architecture uses uppercase subsystem names and lower-case Python
modules. A tracked-file name search found no existing METIS functionality.
The empirical union below is a diagnostic, distinct from Black Star's ORACLE.

| Component inspected | Relationship to the experiment |
|---|---|
| AXIOM, LOGOS | Immutable expression trees, bounded rewrite proposals and existing proof policies. No generative decoder or reference path in routing. |
| SENTINEL v3, NEXUS | Recheck each admitted step and domain. Only internally generated, trusted local problems. External JSON still belongs to the isolated v2 verifier. |
| NOMOS, NOETHER, COSMOS | Reuse the history-conditioned field and sparse observer, clock force conventions and RK4. The field PINN, Fourier operators, graph symmetries and transition networks have different input contracts. |
| ORACLE, EMPIRICA | Physical residual objectives and uncertainty models remain separate. Sigmoid confidence here has no Bayesian interpretation. |
| Conjecture and discovery | Reuse the panel grammar, readers, exact tests, proposal accounting, observation features and atomic checkpoint store. |
| Training and artifacts | Use the tensor digest, geometry write-once publisher and discovery single-writer SQLite store. A step-indexed full-batch loop supports two domains and the JEPA moving target. |

## Observable schema

[State](blackstar/metis/state.py) holds a task type, 24 finite numbers in [−1,1]
and a nonempty set of distinct eligible strategy names. A domain is a public API
type. A motif, law family, split, parent key, noise level, proof annotation, strategy
outcome and teacher parameters never appear in this interface. The training data
join uses a digest of the exact request. Domain-specific masks follow registry
order, independent of caller ordering. The static benchmark offers all actions.
No sequential or outcome-conditioned decision is assumed.

| Positions, zero based | Proof request | Clock history |
|---|---|---|
| 0–1 | Source and target tree sizes / 25 | Sample count / 9 and measured duration / 2 |
| 2–3 | Source and target depths / 14 | First measured position and velocity, tanh |
| 4–5 | Expansion and call limits / 32 | Tanh of first measured force and requested forecast horizon / 4 |
| 6–11 | Ordered mismatch / 51, multiset intersection / larger size, duplicate fractions of each tree, quotient flag, restricted domain flag | Last and mean measured triples |
| 12–23 | Per-tree frequencies of number, variable, addition, subtraction, multiplication and power, in that order | Population SD, range, mean absolute first difference, mean absolute second difference |

Clock positions 6–23 apply tanh elementwise after computing each statistic on the
actual prefix in (q, v, F) order. Differences are per sample. The proof size bound
comes from the AXIOM context guard. Duplicate fraction is one minus number of
distinct ordered subtrees divided by occurrence count. Only the first six entries
survive in the raw-statistics ablation. The constant-state arm zeros all entries.

## Model, supervision and gradients

[Router](blackstar/metis/model.py) takes float32 states [B,24], action indices [A]
and a domain. The eligibility tensor is boolean [B,A]. Two affine–tanh layers
produce z of width D. Each action has a D-dimensional embedding e. Broadcast
them across the action and batch axes. The default hidden width is 32 with
64 and 128 available. All 18 IDs are allocated, including inactive ones.
The 32-wide model has 5,602 trainable parameters.

$$u_{ia}=[z_i,e_a,z_i\odot e_a],\qquad
(\ell_{ia},r_{ia})=W_2\tanh(W_1u_{ia}+b_1)+b_2.$$

Probability and cost are independent sigmoids of the two logits. Multiple
successes and complete failures are legal. With masks M for known binary labels
and C for observed normalized costs, restricted to eligible actions, optimize

$$L=\frac{\sum_M[\operatorname{softplus}(\ell)-y\ell]}{|M|}
+\beta\frac{\sum_C(\sigma(r)-c)^2}{|C|}.$$

An empty component contributes zero. An entirely unsupervised batch is rejected.
The binary logit derivative is (sigmoid − label) / |M|. The cost derivative
is 2β(prediction − cost) times the sigmoid derivative divided by |C|. The
product contributes e times its incoming gradient to z and vice versa.

```text
success BCE ──► logit ─┐
                       ├──► readout ──► [z, e, z*e] ──► encoder and action table
cost MSE ────► sigmoid ┘
clock auxiliary ──► predictor ──► online encoder   (detached arm stops here)
later window ──► EMA target or fixed code ──► stop gradient
policy argmax, search, simulator and independent graders receive no gradient
```

A proof's cost is (expanded nodes + attempted checks + successful replay checks)
divided by (node limit + twice the call limit). The clock cost is measured CPU
seconds t mapped to t/(t + 0.008). It includes numerical grading. Consequently a
fresh timing run can change the fitted tensors. The released time labels allow
a fixed-label refit. These proxies have different scales and units of work.
An exhausted search is a measured zero for success *within the cap*, never a
disproof. An unstable trajectory fails explicitly. Unknown labels and right-censored
costs use separate NaN masks in the loss. An external timeout or resource interruption
leaves the benchmark incomplete. The runner fails closed on missing cells and
requires rerunning the interrupted stage. There is no survival-time extrapolation.

Deployment uses independent probabilities p = sigmoid(ℓ/T) with T = 1 ordinarily.
Mask invalid utilities to negative infinity before maximizing p − λ sigmoid(r).
The first registry index wins ties. The softmax over utilities is an optional
categorical preference, never the success probability. An all-invalid row raises.
Below threshold the action index is −1 and the caller skips execution. The
[runner](blackstar/metis/evaluation.py) charges feature extraction, choice,
selected execution and mandatory grading. It saves the selected predictions
separately from the exhaustive confirmation matrix.

## Scientific execution

**A.** [Proof adapters](blackstar/metis/proofs.py) call the existing layered
search. Compact, inner, outer, breadth, ordered mismatch (edit), learned move
rank, successor value and subtree overlap (bag) have their original meanings.
Edit, rank, value and bag also have width-two variants. Search training uses
the historical objectives, fresh short examples and new weights. A route uses
only legal neighbors. Independently audit coefficients, requests, budgets,
obligations, predecessors and ordered destination. Reconstruct successful
moves and rerun SENTINEL. Replay costs are additional to the identical 12/16
search budgets. A generated witness shows feasibility, not shortest length.
The proof API is scoped to constructed identities with the original domain.

**B.** [Clock adapters](blackstar/metis/physics.py) use dimensionless time and
unit mass. In the reference generator

$$\dot q=v,\quad \dot v=-kq-bq^3-gv+d\cos(1.75t)-cq^5-sq e^{-q^2/2}.$$

Uniform ranges are q₀ in [.55,1.35], v₀ in [−.55,.55], k in [.75,1.55].
In addition to the spring, at most one of b,g,d,c,s is active with respective
ranges [.12,.40], [.09,.36], [.12,.42], [.05,.17], [.50,1.10].
The last two mechanisms occur exclusively on confirmation. Noise corrupts F
only. Learned fields repeat the last observed triple to fill nine slots and
train against 16 independent probes per specialist history. Classical fits
use only the actual samples. The supplied dictionary is (−q, −q³, −v, cos(1.75t)).
The sparse method selects among the four registered supports. Full uses
a truncated pseudoinverse, linear fits only −q, and ridge minimizes squared
residual plus 0.1 times squared distance to (1,0,0,0).

The forecast starts at the final measurement, retaining absolute time. Freeze
the estimated field before the independent grader evaluates it at reference
states. State and force errors are L2 ratios over the horizon with a 1e−9
denominator floor. Phase is the maximum wrapped difference of atan2(−v,q).
Abort at a nonfinite step or |q| or |v| above 10. Differentiating

$$E=v^2/2+kq^2/2+bq^4/4+cq^6/6+s(1-e^{-q^2/2})$$

gives dE/dt = v(d cos(1.75t) − gv). On the predicted path the grader uses
the true energy and trapezoidal external work, taking the largest absolute
defect divided by initial energy (floor 1e−9). Drift includes field error,
integration and quadrature. Thresholds are in the [registration](METIS_PROTOCOL.md).

**C.** [Conjecture regression](blackstar/metis/conjecture.py) uses the public
panel v2, including S6, and the unmodified exact reconstruction stream. Only
four validation parents per domain are available. A nearest-observation selector
uses their measured successes with exact-first ties. A8 is the combined learned
ranker and A4 the learned action scorer. Uniform and shortest are additional
controls. Each strategy receives up to 16 raw proposals. The verifier uses
finite product cross multiplication or an identically vanishing polynomial
Lie derivative. Affine keys and the wedge check separate distinct expressions
from functionally independent invariants. This is a diagnostic of whether
routing is warranted on those panels.

## Interventions

C1 fits separate networks. C2 and C3 alternate full domains with private input
maps or output heads. C4 alternates with shared maps, distinct action indices
and shared interaction weights. Each target run starts its joint schedule on
the other domain. C5 and C6 pretrain in opposite directions for 50 updates
then fine-tune for 50. C7 freezes the state encoder during target training.
C8 uses a nonzero cyclic source-label shift or a synthetic random linear
teacher. Keep Adam moments. Full and half target-only controls separate total
updates from target presentations. Private maps change parameter counts.
All use the same target examples at each target update. The held-out action
experiments mask beam_bag or ridge during training. The alternative encoder
projects ten fixed method attributes (beam, breadth, learned, goal comparison,
local order, explicit basis, constrained fit, compact model, direct comparison,
learned direct score). See [the exact mapping](blackstar/metis/state.py).
These are limited hand-coded descriptors.

The optional clock auxiliary reuses [JEPA](blackstar/jepa/auxiliary.py).
Predict a window shifted by one .15 interval including one new clean measurement
during training. Its loss is 0.1 times mean squared unit-vector distance.
Compare a detached EMA target (decay .99), fixed orthogonal observable embedding,
detached online features and cyclically shuffled future windows. The predictor
adds 1,088 trained parameters in each arm and is stripped at inference. The lag
is supplied only to the training predictor. The ordinary model has no future input.

## Public design references

* [TypeSafe](https://typesafe.ai/) describes typed decisions and confidence.
  The [API](https://api.typesafe.ai/docs) and [schema](https://api.typesafe.ai/openapi.json)
  expose choice, confidence and probabilities. Internal architecture, training
  recipe and calibration validity on these tasks remain unknown.
* The [LAYA repository](https://github.com/NandhaKishorM/laya) and
  [model card](https://huggingface.co/convaiinnovations/laya) describe
  single-pass typed decisions, probabilistic outputs and abstention. These
  motivated the interface. We used no LAYA weights or hosted inference.
* Jiawei Li's [paired evaluation](https://arxiv.org/abs/2610.02267) reports
  order sensitivity, threshold-selection bias and omitted preprocessing costs.
  These motivate paired requests, explicit tie order, separate calibration
  and end-to-end billing. Their task-specific results do not establish performance
  on scientific reasoning. METIS is an original supervised implementation.
