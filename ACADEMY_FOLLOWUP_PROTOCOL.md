# Academy II follow-up · preregistration

This extends [Academy II](ACADEMY_II.md) at `99cc2eb`. It has three
questions. The earlier scores motivated the design. They are excluded
from the new test populations.

[Configuration](configs/academy_ii_followup.json), [batch commitment](results/academy_ii_followup/design.json)
and commitments for [A](results/academy_ii_followup/panel_A.json)
and [B](results/academy_ii_followup/panel_B.json) were frozen at
`8b04df4`. The questions and 128-bit keys were drawn by an
[isolated standard-library author](examples/academy_followup_holdouts.py)
in a sibling directory. Only dummy keys have been used for development.
The generator and support are public. There is no independent human
custodian.

Commit this document before fitting. Lock all last-checkpoint digests,
linear controls and scoring code before opening either sample. Score A
first and preserve it before opening B. Never alter the treatment, data
or analysis in response to A. Report both panels even if they disagree.
Archive individual outputs and keys outside the checkout. Retain the
first results. Clearly label any later diagnostics.

## Confirmatory questions

Use paired training seeds **7, 8, 9, 10, 11**. A is the primary panel.
B checks direction on disjoint mathematical groups with the same training
runs. For each question the stated effect must be strictly positive in A
and then B for directional support here. A zero or a reversal fails this
criterion. These are descriptive comparisons with no significance claims.

1. **Does strict order improve transfer at a fixed learning rate?**
   Use Small strict minus Small shuffled at constant `0.0005515` on
   parameter accuracy. Average the three family rates equally. Also
   measure the change in this contrast relative to cosine with matching
   summed rates. This secondary interaction tests sensitivity to decay.
2. **Does hiding digit identity help read novel exponents?** Compare
   `digits` minus `varied` on the fraction with all four fields correct
   in the central slice defined below. Keep unreadable inputs in the
   denominator. Compare the canonical reader separately.
3. **Does counterbalancing an irrelevant offset improve decrement
   transfer?** Compare `crossed` minus `original` rounded decrement
   accuracy with true operands on the same central slice. Also measure
   the change under a large irrelevant offset. A correct rounded answer
   may hide a biased raw output.

The central slice has canonical order, x, b = 3, **three-digit** a
and n = 7, 8 or 9. Each panel has 16 coefficient suffixes crossed
with three powers, hence 48 derivative groups. Report means, sample
SDs, per-seed differences, counts and conditional central 95% group
intervals. No arm is selected from validation or test scores.

## Populations and independence

Use the unchanged development catalogue of 480 training and 84 validation
prompts. The [auditor](blackstar/academy_ii/followup/panels.py) derives
input groups, answers and assignments independently. Validate full
coverage, symbolic equality over real variables, absence of previous
Academy II groups and disjointness of panels. Reserve the entire
earlier external support (sums 60–68, roots 85–96, degrees 7–9 with
training-range coefficients). Separate problem identity and target
identity. A new scalar input is allowed to have a familiar answer.

| Stratum per panel | Design | Primary unit |
| --- | --- | --- |
| Parameter addition | 23 familiar sums, two unused unordered addend pairs each | Sum for resampling |
| Parameter linear | 12 unused coefficient pairs crossed with eight familiar roots | Pair and root crossed |
| Parameter derivative | Five unused coefficient combinations at each of degrees 2–6 | Canonical derivative |
| Scalar shift | 32 sums and 32 equations, 16 new answers twice in each family | Scalar target |
| Factorial | 288 derivatives in 24 representations each | Coefficient suffix block |

Each panel has 167 parameter prompts, 64 scalar-shift prompts and
6,912 factorial prompts. The two panels share 63 scalar targets and
underlying templates. They have no common mathematical groups or
derivative targets. Small historical addition operands below 20 on both
sides are excluded. The scalar shift also changes magnitude. No claim
of a pure answer-novelty intervention is made.

For each suffix s sampled from 10–89 use `a = 200 + s` and `a = 2000 + s`.
Use n in 4–6 (familiar), 7–9 (unseen one digit), 10–12 (unseen two digits).
Every target is the derivative of `a*v**n+b`. Represent it with all
combinations of the following factors.

* Offset 3, a swapped digit, or 314. For 4–6 swap with 7–9 and vice
  versa. For 10–12 use 4–6 in order. In the one-digit swap pair the
  digits stay fixed as a multiset while their roles move.
* Canonical `a*v**n+b`, commuted `v**n*a+b`, combined reorder
  `b+v**n*a`, or `b+(v**n)*a`. The last two forms are withheld from
  all readers. The parentheses intervene on syntax only.
* Original x or previously unseen y.

Widths of numeric operands also change their magnitudes. The masked
reader cannot see which digits changed. Its inputs retain token count,
position and syntax. No alternative view counts as a new primary group.

## Fixed-budget training

The [committed banks](results/academy_ii_followup/exposure.json.gz)
fix ten presentations per training example. Reuse the Academy II optimizer,
FP32 CPU, one thread, AdamW, batch 16, norm clipping at 1, 300 updates,
validation every 25, per-example mean supervised cross-entropy, 24-token
greedy limit and EOS rules. All 180 decoder cells see **22,400** labels.
Shuffle, strict, replay and reverse differ only in whole-batch order
within an architecture, seed and rate policy. Keep within-family order,
initial tensors, batch membership, learning rates and label counts
paired. Use last-step weights exclusively. Audit the per-step rate
and the learning-rate sums assigned to each family.

| Policy | Updates 1–300 | Sum of step sizes |
| --- | --- | ---: |
| flat (primary) | Constant 0.0005515 | 0.16545 |
| start | Constant 0.001 | 0.30000 |
| cosine | Academy II schedule with initial 0.001 and minimum 0.0001 | 0.16545 |

For cosine use `t = 0,...,299` and `0.001*(0.55+0.45*cos(pi*t/300))`.
Matching the sum controls nominal step mass. Adaptive optimizer states,
gradients, recency and parameter trajectories can differ. Compare Small,
original Nano and Rotary Nano separately. Report replay minus strict
forgetting on addition and equations using the peak-to-final validation
drop, with loss increase from minimum and zero-floor checks. Score raw
decoder responses on the parameter and scalar-shift sets plus the
canonical x, b = 3 view of each factorial group. Report exact text,
independent rational equivalence, invalid, unterminated, unsupported,
wrong and abstaining outputs. No training traces or verifier feedback.

## Field and arithmetic isolation

Fit four matched readers from scratch per seed for 300 steps using the
original tagger, learning rate 0.002 with cosine decay, and original
token-role targets. `canonical` sees only the standard layout. `varied`
cycles through six layouts (three orders, x and t). `digits` uses those
same six layouts with each digit token mapped to zero. `classes` also
maps lowercase single-letter variable tokens to x. Masking is applied
at training and inference. Copy predicted roles from the original
unmasked input. Report coefficient, exponent, offset, variable,
all-fields and readable fractions. All four roles are required to run
the strict renderer. Show the effect of repairing one field at a time
using the oracle after raw predictions are frozen. Do not give a model
any repaired input during prediction.

Fit two pairs of numerical units per seed on the original primitive
streams (independent product and decrement labels, no calculus labels).
Use the original 300 cosine updates from 0.03, projection, penalty,
clipping, paired initial tensors and 16 presentations per head per step.
`original` uses one fixed offset per input. `crossed` changes only the
decrement stream. For each (u,v), cycle the 15 visits through −3, 0
and 3 five times each with a deterministic phase. The two heads have
disjoint parameters and a common norm clip. A separate, rank-checked
linear least-squares decrement is fitted to the training labels only,
with the original learned multiplier. Exact arithmetic is an oracle.

Evaluate every reader with exact arithmetic and with the two learned
systems. Use supplied field and output slots, route, rounding to nearest
integer with ties to even, and rendering. Separately supply the true
operands to each arithmetic system. On each matched factorial example
record these indicators.

* E is success using predicted fields and exact arithmetic.
* N is success using true fields and learned arithmetic.
* J is success using predicted fields and learned arithmetic.

Retain all eight combinations. E and N are interventions for diagnosis.
An error may be masked by a second error. Compare single-field repairs,
abstentions, and exact fields plus a correct answer. An unused offset can
be wrong even if the derivative is right. Report paired results for
renaming, commuting, combining orders, adding parentheses, exchanging
degree and offset, and changing coefficient width.

With true fields record both raw outputs, signed and absolute residuals,
the margin `0.5 − |prediction − target|`, ties, correct rounded integers
and the joint result. Compare FP32 forward values with an independent
exact-rational evaluation of the **same stored binary weights**. Separate
parameter error, arithmetic roundoff, and crossing a half-integer
decision boundary. Report cases where arithmetic precision changes a
rounded decision. Verify controlling arithmetic with exact constructions.
These tests assess execution in assigned roles. Autonomous rule discovery remains untested.

## Uncertainty and resource accounting

Average seeds before resampling mathematical observations. Run 5,000
paired resamples with local RNG 71391, using identical draws across
conditions in each panel. Keep all equivalent views together. For the
parameter endpoint resample sums, linear pairs crossed independently
with roots, and derivative groups. For the central slice resample suffixes
with all three powers retained. Preserve five paired seed values and
their sample SD separately. Report the same endpoints on B without
pooling A and B as independent fits. Other tables are diagnostic.

Execute sequentially in fresh worker processes after dataset tests and
short smoke runs. Record timings, peak process memory, label counts,
initialization, tensor and log hashes. Compare recreated cosine cells
and original components at seeds 7–9 with the earlier tensors. Recheck
selected fits from a clean checkout and distinguish same-runtime repeats
from independent verification. No Genesis, Proto, GPU or paid service.
