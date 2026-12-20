# Academy II follow-up evidence

[Research report](../../ACADEMY_FOLLOWUP_REPORT.md) ·
[Preregistered comparisons](../../ACADEMY_FOLLOWUP_PROTOCOL.md) ·
[Secondary checks](supplement.md) ·
[PowerShell commands](../../ACADEMY_FOLLOWUP_REPRODUCTION.md)

From the checkout, run `python -S -m examples.review_academy_followup`.
The [lightweight review](../../examples/review_academy_followup.py) uses
the standard library. Pass `--external PATH` for a recount of the original
prediction files. [Python-only steps](../../ACADEMY_FOLLOWUP_REPRODUCTION.md#verify-with-python-alone)
include the archive hash.

## Read the tables first

| File | Unit of a row | Interpretation |
| --- | --- | --- |
| [Curriculum](tables/curriculum.csv) | Panel, decoder cell, seed | Accuracy columns are fractions. Outcome columns are counts. Training resources repeat across A and B. |
| [Paired effects](tables/contrasts.csv) | Panel, metric, contrast | Signed differences in rate units. Multiply by 100 for percentage points. |
| [Readers](tables/readers.csv) | Panel, reader, seed, subset | Integer counts. Use `n` as the denominator even if a field was unreadable. |
| [Arithmetic](tables/arithmetic.csv) | Panel, unit, seed, subset | True operands only. The three outputs are original units, counterbalanced units and a least-squares decrement combined with the original multiplier. |

`parameter` uses the 25 familiar-format power questions in component tables.
The decoder parameter metric gives equal weight to the three family rates
on all 167 questions. `central_base`, `central_swap` and `central_wide`
use the same 48 derivatives in x at three offsets. `base` is the 288
canonical x prompts with offset 3. `all` means 6,912 input views for
readers and 864 unique triples for arithmetic. The columns in a CSV
can differ in scale, particularly rates versus counts.

## Machine records

* [Design](design.json), [exposure](exposure.json.gz) and external
  commitments [A](panel_A.json) and [B](panel_B.json) precede training.
  `exposure.json.gz` stores the five [300,16] banks, permutation digests
  and exposure by prompt, mathematical group, family, difficulty and time.
* [Smoke](smoke.json), [training audit](training_audit.json) and
  [fits](training.json.gz) cover the initial smoke check and all
  210 experimental fits. Keys have the form `small_strict_flat-7`.
  Each fit includes actual rates, timing, validation curves and file and
  tensor hashes. `forgetting` includes peak step, peak and final accuracy,
  their difference, and final loss minus its minimum.
* [First panel](A/summary.json) and [second panel](B/summary.json) give
  the seed order, estimates, differences, denominators and hashes.
  `group95` is the central 95% interval of the paired group resamples.
  `sd` measures between-seed variability. `order_by_rate` subtracts
  a cosine order effect from the corresponding constant-rate effect.
  `wide_minus_base` compares decrement accuracy at offset 314 with
  offset 3. Its `crossed-original` entry is a difference of effects.
* Each panel's `predictions.json` contains file digests and resource
  measurements. The [A](A/scores.json.gz) and [B](B/scores.json.gz)
  archives contain `decoders`, `readers`, `arithmetic` and `curriculum`.
  They are gzip-compressed UTF-8 JSON. Each named method includes a
  seed suffix. Read arrays in the declared order 7, 8, 9, 10, 11.
* [Diagnostics](diagnostics.json.gz) records the second parser,
  training-answer reuse, effective reader inputs and full-support
  arithmetic bounds. [Recount](recount.json) uses only the Python
  standard library to check literal decoder answers, copied fields
  and integer decisions. [Repeat](repeat.json) compares seed 11
  on a clean source export. [Restart state](restart_check.json) checks
  its optimizer, scheduler, RNG and logs after removing timing fields.
  [Reanalysis](reanalysis.json) compares raw
  predictions and score content after redrawing both panels and reloading
  all models. These checks leave the first measurements unchanged.
* [Refit records](refit/training.json.gz) and the [second training lock](refit/training_audit.json)
  come from a clean 210-fit run of `b4fbecf`. The [comparison](refit/comparison.json)
  records both training digests and all differences against the first
  sweep. The [restart check](refit/restart_check.json) compares the
  contents of every final file except elapsed seconds and throughput.
  The original checkpoint archive corresponds to the first lock.

For example, inspect the decrement results for the initial numerical
unit at each seed without loading a model.

```python
import gzip
import json

with gzip.open("results/academy_ii_followup/A/scores.json.gz", "rt", encoding="utf-8") as f:
    scores = json.load(f)
for seed in (7, 8, 9, 10, 11):
    row = scores["arithmetic"][f"original-{seed}"]["central_base"]
    d = row["decrement"]
    print(seed, d["correct"], row["n"], d["min_margin"], d["decision_flip"])
```

## Reader diagnostics

For each reader, `cells` contains marginal counts by factor and
`cell/width/band/offset/order/variable` for every 48-prompt cell.
`tokens` gives a confusion matrix by actual row and predicted column
in the order other, coefficient, degree, offset, variable. Its span
counts require the exact set of token positions for that role. The
single-field tests replace just the named field after prediction and
apply exact arithmetic. `repair` is the resulting correct count,
`rescue` counts new successes and `disrupt` counts lost successes.

The eight counts from `original_000` to `original_111` cross three
indicators in this order. The same keys exist for `crossed` and `linear`.

| Bit | Fields | Arithmetic |
| --- | --- | --- |
| E | Learned | Exact |
| N | Supplied | Learned |
| J | Learned | Learned |

For example, `010` means the numerical system succeeded on true inputs
but both paths using the copied fields failed. `001` captures a joint
success despite two failed component tests. A zero denotes lack of
verified success. Separate counts track abstentions and unsupported
answers. `groups` measures any-view and all-view success. `pairs`
reports both correct, lost and gained on matched interventions.
For equivalent targets, consistency requires two gradeable outputs
with equal normalized coefficients. It can include agreement on a
wrong answer. Coefficient width and exchanging degree with offset
change the target, so no agreement count applies.

## Arithmetic diagnostics

For inputs `[a, n, b, 1]` let `y` be the target integer, `r` the exact
rational function of the stored binary parameters and `p` the raw
floating-point output. Then `p − y = (r − y) + (p − r)`. The first
term is fitted-function error. The second is forward roundoff.
`mean_decrement_terms` attributes the first term to the mean of
`w₀a`, `(w₁ − 1)n`, `w₂b` and `w₃ + 1`. Signed contributions can cancel.

A positive `margin = 0.5 − |p − y|` ensures the correct rounded integer.
A negative margin ensures failure. At zero, the even neighbour wins.
`rounding_rescue` counts successful decisions on inexact raw values.
`decision_flip` counts changes between rounding `p` and rounding `r`,
including moves between two wrong integers. `tie` includes every exact
half-integer. `target_boundary` counts ties adjacent to the true answer.

The finite-support check uses four products and at most three additions
in round-to-nearest binary32. For unit roundoff `u = 2⁻²⁴` the standard
forward bound is `7u / (1 − 7u)` times the sum of absolute products.
It follows by bounding products of up to seven rounding factors between
`(1 − u)⁷` and `(1 + u)⁷`. Every operand is exactly representable and
the tested binary parameters have denominator at most 2⁶⁴, safely
away from underflow on this range. A decision is certified only when
the entire enclosure is on one side of the half-unit boundary.
The multiplication identity check uses the first three weights
`[1, 1, 0]`, a final input fixed at 1, and products below 2²⁴.
The bounds concern stored parameters on a finite integer domain.

For a separate check, the lightweight review writes all four coefficients
over a common denominator D. If S is the sum of scaled products, H the
sum of their absolute values and t the target, it compares
`(D − 2|S − Dt|)(2²⁴ − 7)` with `±14H` using integers. A value above
the upper threshold certifies a hit. A value below the lower threshold
certifies a miss. Otherwise the bound is inconclusive, including ties.
The review compares every 80-input cell to its recorded counts. Replacing
t by the integer nearest S/D then checks whether the rounded value itself
is determined. A wrong answer may be too far from t to be correct while
its enclosure still spans two wrong integers.

## Exploratory checks after both panels

The [answer audit](answer_audit.csv) includes six split and family
combinations for each direct fit and panel. The
[calculation](../../examples/audit_academy_answers.py) reconstructs
labels from integer syntax. It compares the emitted strings literally.
`eligible` counts outputs equal to at least one label in that row's
stratum. `exact` counts hits in their original positions. `matching_pairs`
counts matches across all output and label positions, including the
diagonal. If string s occurs as an output f(s) times and as a label g(s)
times, it contributes f(s) × g(s) matching pairs. Each output is equally
likely to reach each position under a uniform random permutation.
Expected accuracy is therefore `matching_pairs / n²`. All n responses
remain in the denominator. The parameter comparison averages the three
family rates equally for each fit, then pairs the orders within seed.

[The arithmetic audit](arithmetic_audit.json) records both bounds and
matched changes in the rounded decrement when varying a or b at fixed n.
[The calculation](../../examples/audit_academy_arithmetic.py) uses the
stored binary coefficients and integer arithmetic. `coefficient` adds
1,800 to a. `swap` replaces 3 with the degree-specific alternative digit
in the protocol. `wide` replaces 3 with 314. `changed` includes `lost`,
`gained` and `different_wrong`. The last category compares two distinct
incorrect integers. `exact_shifts` are the shifts in the unrounded
function before floating-point evaluation. The degree entry concerns
the change in residual, so the actual target increment is subtracted.

[The order audit](order_audit.json) reconstructs the index permutations
using the [standard library](../../examples/audit_academy_order.py).
It checks them against each fit and records the 300 family symbols for
each schedule. A, L and P denote addition, linear equations and powers.
For each family it reports the number of updates since its final batch
and the mean and maximum elapsed updates since the final appearance of
its 160 individual prompts. In `equations`, `positive_seeds` counts
fits with any correct exact answers on validation at each indicated
step. The paired loss increase compares the changes from 200 to 300.

[The layout audit](pattern_audit.json) uses a
[separate standard-library implementation](../../examples/audit_academy_patterns.py)
of token boundaries, slot positions and copying. It reconstructs all
reader outputs from the saved tags. For Digits and Classes it counts
each distinct transformed input once per seed. `#` stands for one hidden
digit. `all_tags_by_pattern` requires every position correct in every
view sharing that input. `tag_variation` counts patterns that gave more
than one predicted tag sequence in a single fit. `between_panels` tests
how many masked sequences and assignments the two samples share.

[Sensitivity](sensitivity.json) uses the same frozen outputs.
`parameter_power_hits_per_group` counts correct direct responses across
180 cells for each of the 25 parameter derivatives, sorted by frequency.
For each response the second parser declined among primary mismatches,
a restricted integer calculation checks for a counterexample at 1 and 2.
Agreement on these points is inconclusive. The procedure never runs
model text as code or changes an original grade.

`terms` evaluates the affine map with exact binary parameters on the
same 4,320 supported triples per unit as the enclosure study. Each entry
gives hits, gains, losses and changed rounded integers when the term
involving a, b or both is set to zero. The coefficient and offset should
be irrelevant to decrement. Deleting a term is a diagnostic intervention
using that knowledge. It does not change any model or evaluation arm.

`rounding` compares exact arithmetic and FP32 on both the supplied table
and the unique triples copied by the four readers combined. The tables
include the 25 parameter probes. A distinct misread tuple can be used
on many prompts. [Precision trace](precision_trace.json) counts every such
use for triples that changed a rounded integer or the rendering guard.
An empty panel means no change. An unsupported degree can still be
shown to differ from the reference degree by direct integer comparison.
