# Predicting mathematical structures from the unmarked input tree

## Registration X

The harmonic implementation and pilot ran before this study. This is a
second application of the [same optional loss](JEPA_PROTOCOL.md), after
closing H and while T is running. No H or T score determines a setting
here. The motivating PR #6 unmarked tree reader copied all operands but
missed the inner shift on 240/240 evaluations. The marked reader received
a power location we will withhold. Ask whether training on representations
of two transformed trees can improve **joint recognition** without any
such hint at inference.

### Domain and hypotheses

All variables and coefficients are dimensionless and real. In this finite
study a source represents

    H = 5 v²                 J = 2 v²
    R = H + s b              G = a Rⁿ + (1−s)b
    F = Jᵐ G                 s,m in {0,1}

Use new sums and products of identical variables to write H and J without
numeric tokens. Only a, n and b are numeric tokens. Use signed nonzero
integers for a and b with distinct absolute values, n in {2,3}. Do not
supply a location, selected operation, coefficients, degree, target
structure or derivative to the context network. It receives the same
typed tree as the PR #6 global TreeReader. Exact parsing, operand slots,
numeric token spans, a shared grammar and the interpretation of the
output tags are supplied. The network decides all token roles and both
switches. It sees no literal or variable identities. Copy predicted
spans without repair. No autoregressive search.

For positive powers, ordinary differentiation gives

    G′ = 10an v Rⁿ⁻¹
    (JG)′ = 4a v Rⁿ⁻¹ [5(n+1)v² + s b] + 4(1−s)b v.

Use this supplied renderer and exact arithmetic only **after** predicting
the fields and switches. Provide a separate deterministic exact control
using structural decomposition of the source. Check the derivative with
SENTINEL v3 and independently compare exact polynomial coefficients. Audit
the raw results using forward dual numbers at enough distinct points for
the degree bounds. A valid derivative can omit a term irrelevant to that
derivative. Count it separately from a complete reading. Retain abstentions,
ungradable expressions, verifier refusals and disagreements. Include all
examples in denominators. The learned system can neither call a solver
during prediction nor use the grading outcome as feedback.

X1 tests transfer to s=m=1 after training on 00,10 and 01 only.
X2 tests the same held-out inputs after a limited intervention in training.
The intervention exchanges two labels on **different examples by changing
their actual expressions**. Change a 10 example to 11, and a 01 example
to 00, on a single H form reserved for development. This preserves both
marginal switch frequencies. Give X2 ten joint examples out of 480. Keep
training row order, number of presentations and initial weights paired
with X1. Changes in token counts and example difficulty across X1 and X2
are possible. Report the A and B differences between these settings on
the common test population as secondary comparisons. They are dependent.
Within each study use identical prompts, labels and supervised token
counts across treatments.

Hypothesize higher joint accuracy for B than each control, on each study.
A floor or ceiling is informative about the measurement's resolution.
It precludes a claim that two training objectives are equivalent. No
subsequent attempt to balance the classes or select new templates using
these test scores is permitted in this comparison.

### Panels and exposure

Use six development trees for H, indexed as follows.

| Index | Write H as |
| --- | --- |
| 0 | (v+v+v+v+v)v |
| 1 | (v+v)(v+v) + vv |
| 2 | v(v+v+v+v) + vv |
| 3 | v(v+v+v) + v(v+v) |
| 4 | v(v+v+v) + vv + vv |
| 5 | v(v+v) + v(v+v) + vv |

J is either v(v+v) or vv+vv. Use explicit multiplication in serialized
inputs. Train on x. Rename the evaluation variable to z and use unseen
operand orders. Within each H use an eight-row pattern, two 00, two 10
and four 01 with alternating J, repeated ten times. X2 changes two rows
per repeat on H5 only. Validation uses new inputs of the training forms,
with no checkpoint selection. Use ten complete shuffled passes over the
training set. Derange entire pairs of auxiliary targets for E within
each batch. Disallow reassignment to the same source template and
audit residual coincidences of target shapes. Some different inputs
necessarily give the same anonymized derivative tree.

* Primary **combo** panel. Hold out all 11 inputs on H1 and H2 in the
  pilot, H3 and H4 in confirmation. Cross the two H and two J forms.
  Both subexpressions have been encountered separately. Use 12 pilot
  and 24 confirmation problems per H,J pair.
* **Seen** control. The same factors with s=0, m=1 and fresh numerical
  groups. This reuses training structures by design.
* **Novel** diagnostic. A new H consisting of v(v+v) plus three vv
  terms for pilot or five vv terms in confirmation. Cross both J
  forms with both s, at n=2 to stay inside the tree budget. Use
  the same number of groups per cell. No other new-level claim.
* Separate smoke data exercise every path, using H0 on combo and a
  different novel expression. Only smoke results may inform debugging.

Use fresh exact polynomial groups across roles, stages and the historical
catalogues. Exclude collisions of inputs, derivatives and products by v
including across those three roles and variable renaming. Shared examples
in paired study arms are counted once. Check masked layouts and typed
associative-commutative trees. Keep the primary trees disjoint from all
development, smoke and other stages' test trees. New canonical targets
can share a masked target shape. Record those counts. Freeze inputs
separately from labels, banks, generators, verification and scoring
before any pilot fitting.

### Target mechanism

Expose the original 64-channel concatenation of the root and coordinatewise
maximum over nonpadding nodes before the route classifier. Width 32,
six propagation rounds. Two auxiliary tasks apply to the **same initial
prompt**. The predictor sees the operation identifier 0.5 for the tree
of D(F) and 1 for the tree of vF. The first is the derivative rendered
by the supplied compact formula. The second retains the input structure
and multiplies by v. Use the same encoder without tag and route heads
on both transformed trees. C uses the fixed observation code applied to
a count vector of input node types and directed operand roles in each
transformed tree. Its target is a coarser summary. No transformed tree,
role labels, derivative, location marker or target-side padding is
used to obtain a forecast. `short` uses D alone. Measure skill on
both operations. A constant derivative shape can be easy to predict.
Report raw ambiguity, verification, correct operands and the switches
individually along with representation diagnostics.

### Statistical decisions and sequence

Use the same A–E, stop, short, light, heavy, initialization, EMA,
separate clipping, time prefixes and lock-before-score sequence as H.
The original reader uses FP32, constant AdamW rate 0.002, clip 1, token
cross entropy, 300 updates of batch 16, sequential on one CPU thread.
No auxiliary term at validation or observable inference. Use the same
weight grid, three pilot and five new confirmation seeds. Independently
select the best mean B combo joint recognition in the pilot for each
setting, ties to lower weight. Freeze the pilot-derived CPU prefixes
and selected weights before confirmation fits. Preserve first outcomes.

Primary endpoints are B minus A,C,D,E at equal updates and B minus A
at the approximate CPU prefixes in **joint recognition**, higher better.
Also compare B minus A in correctness of operands, shift, product and
verified derivative at equal updates. Report signed differences,
between-seed SD, individual seeds and the 4,000-draw paired bootstrap of
seeds and cases conditional on the four fixed templates. Vary seeds and
cases separately while preserving template counts. This describes
variation at these templates. With digits and names masked, many
examples induce the same representation. Report the small number of
distinct effective inputs and a separate whole-template sensitivity.
No population inference for arbitrary expression grammars.

As in H, require all five primary intervals strictly favorable to claim a
benefit beyond the controls for that setting. No multiplicity correction.
No claim of general mathematical reasoning, autonomous differentiation or
proof discovery.
