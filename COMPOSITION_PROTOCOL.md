# Geometric and compositional intelligence · registered studies

This work branches from [the audited geometric tip](results/composition/baseline.json)
at `096953f7919a5e28cdff254b69debf24798eb3a1`. The five open proposals
beneath it supply verification, transfer, Academy II, the operand follow-up
and geometric mechanics. Version 0.5.0 stays unchanged.

## Common decisions

Use one CPU thread, PyTorch deterministic algorithms, sequential fits and
the existing `training.fit` loop. Use AdamW (default betas, ε and weight
decay), global norm clip 1, batch 16, constant rate and no early stopping.
Evaluate last weights for primary comparisons. Only separate smoke data
can be used for debugging. Commit each generator, design, hypotheses,
inference, scoring and analysis before its first pilot fit. Freeze all
pilot and confirmation weights before opening test scores for that study.
Any confirmation compute prefixes come solely from pilot CPU measurements.
Preserve the first results. Record amendments and any exploratory work.
Commitments are public and procedural. No external blinding is claimed.

A contrast subtracts the second arm from the first within seed and group.
Report the arithmetic mean, all paired seed differences and sample SD
across seeds. The registered direction is met on this fixed confirmation
sample only for a strict improvement of the mean with complete primary
coverage. A tie or unresolved comparison does not support it. Pilot means
do not affect this rule. Use 4,000 paired percentile bootstrap draws,
resampling seeds and groups independently with replacement. Use the same
group draw across drawn seeds and arms. Keep paired views together.
Stratification is specified per study. Report 2.5% and 97.5% endpoints.
These descriptive intervals are conditional on the training data, systems
and software. Five seeds cannot resolve small training effects reliably.
There is no adjustment for multiplicity or claim of statistical significance.

Record seed, initial and final model digests, version, data and order hashes,
effective exposures, supervised labels, rates, clipping, optimizer steps,
RNG states, validation curves and checkpoint hashes. Store weights, full
histories and raw inference under a new ignored `runs/` root. Publish compact
records, including every failed outcome. Record process CPU time from sampling
through optimizer update, elapsed time and peak process memory. Exclude
validation and disk checkpoints from the update timer. Sequential fits in
one interpreter share its high-water mark. Target less than 2 GiB, stop
at a measured 3 GiB. Repeatability on the same stack, independent reference
checks, new training seeds and outside replication are separate evidence.

## A · Can a reader recombine two learned choices?

[Design commit](https://github.com/calebaiken/Black-Star/commit/0e2e7137075abc7d3af5543236473c083223f842)
· [Configuration](configs/composition_algebra.json)
· [Checksums](results/composition/algebra/design/index.json)
· [Population generator](blackstar/composition/algebra_data.py)
· [Models](blackstar/composition/readers.py)

All variables are real and dimensionless. The task is to differentiate
`v^m g(v)`. Two bits select the supplied operations.

| Family | Shift s | Product m | g(v) | Role |
| --- | ---: | ---: | --- | --- |
| power | 0 | 0 | a vⁿ + b | train, validate, test |
| shift | 1 | 0 | a (v + b)ⁿ | train, validate, test |
| product | 0 | 1 | a vⁿ + b | train, validate, test |
| composition | 1 | 1 | a (v + b)ⁿ | held out throughout fitting |

The outer product is with v itself. All four factors and their placement
are known to the rule library. The learned readers decide both bits and
select a, n, b and v. The fixed renderer supplies the chain, power and
product rules, including reconstruction of g when m=1. Its main comparison
uses exact multiplication and decrement. A separate comparison substitutes
independently supervised neural arithmetic. Neither route is an example of
learning the calculus rules from scratch.

### Holdouts and reference labels

Use disjoint catalogues for smoke (399), pilot (301–303) and confirmation
(311–315). A stage shares data across seeds. Freeze the expanded rational
coefficients from the binomial theorem and coefficient-wise differentiation,
alongside an independent reconstruction by the bounded answer grader.
Exclude exact canonical input or derivative collisions even across roles,
stages, commutations, variable names and additive constants that vanish
during differentiation. Compare to [historical keys](results/composition/algebra/prior.json.gz)
from Dynamics, transfer, width and sensitivity probes, Academy II and
the external Academy panels. Use prior data solely for exclusions.

* Each full stage trains on 160 examples per family, with 16 more for
  validation. Magnitudes of a and b range from 5000 to 8999, n from 2 to 6.
  The training sign pairs are (++), (−+) and (+−). Variables are x and t.
  Training ties the orders of multiplication and addition, either both
  standard or both reversed. Validation adds outer parentheses.
* Evaluate the two previously unseen mixed orders for every family.
  Check disjoint strings after replacing whole digit runs by one marker
  and all variables by one symbol. Record the overlap of commutative tree
  shapes separately. Only composition is an unseen tree after ignoring
  names, values, parenthesization and commutative order. The smoke and
  pilot stages share the structural design. No new syntax claim extends
  beyond the contrast with training.
* The confirmation has 32 ordinary `layout` cases per trained family and
  16 each for the simultaneous-negative, larger-coefficient (50000–89999),
  degree (7–9) and half-integer coefficient shifts. Add 48 composition cases.
  The pilot uses 24, 12 and 36 respectively. Each group contributes its
  anchor once. Separately score a renamed view (w or z) and a reordered
  view with only the syntax changed. Compare changes within group. No view
  increases the primary denominator.
* Indecomposable syntax, out-of-language inputs, failed decoding, missing
  EOS and abstention have explicit statuses. The fixed off-task fixtures
  in the scorer measure scope separately. No response is repaired or
  discarded. A wrong or absent answer scores zero for all-input correctness.
  Unsupported syntax makes no mathematical truth claim.

### Readers and matched practice

Use FP32. The existing noncausal 64-wide, two-block, four-head tagger
predicts the five historical roles. The first and last control positions
predict s and m with labels 0 and 1. An illegal route is an abstention.
No answer digits enter the reader. Compare these paths.

| Path | Supplied structure and access |
| --- | --- |
| raw | Original tokens, copy selected spans |
| masked | Replace digits by zero and variable names by x for the classifier. Copy from the original string. |
| grammar | Same masked logits. Supply lexical grouping and exactly one signed number per role. Choose the highest-scoring permutation of the three numbers and restrict both switches to binary labels. |
| tree | Exact typed parse including numeric spans and operator slots. Six rounds of shared 32-channel messages on the tree. Merge the two directions of operand order at + and ×. Learn the leaf tags and route bits. |
| exact | Match a supplied AST library to obtain all fields and switches. |
| symbolic | Bounded SENTINEL input grammar and SymPy differentiation. |
| Small | Existing 64-wide two-block causal baseline, 128-token context, answer-only training, greedy limit 64 tokens including EOS. |

Every prompt passes the same syntax and single-variable scope check. Token
and direct models receive no AST or family label. Grammar is a postprocessor
of masked scores. Treat it as paired with that fit. Grade final expressions
by exact rational coefficient agreement with the reference. Record exact
text, token-role matches, each field and bit, complete fields, and **joint**
correctness of all four fields and both bits. Correct derivative text alone
does not establish that b was read correctly. On valid derivative inputs,
measure solver and rule controls alongside failures of the learned paths.

Use 300 updates, 10 passes, rate 0.002 for all readers and 0.0005515 for
Small. Share initialization for compatible models. Cross the masked reader
and Small with four orderings. Train the raw and tree arms only in shuffle
order. Move intact homogeneous minibatches. Preserve within-family batch
order, exact row multiplicity, supervised tokens and total rate exposure
within an architecture. Shuffle, strict (power then shift then product),
reverse and cyclic orders apply only to the first 240 batches. All four
end in the **same 60 interleaved batches**, two full passes. Measure validation
every 20 updates. For each family report peak accuracy through step 240,
its drop to step 240 and its drop to step 300, using the same pre-block
peak. Negative drop denotes an improvement over that peak. Use full tag
sequence accuracy including switches for readers and exact answer accuracy
for Small. Also record test accuracy before and after common practice on
the same frozen groups. No comparison selects a checkpoint.

### Independent primitive experiments

[Units and controls](blackstar/composition/arithmetic.py) use x = [a,n,b,1].
A fresh initialization of the existing NMU or NAU has one supervised
head and one frozen head. Multiplication and decrement receive separate
fits, gradient clips and losses. Neither sees a product or decrement in
its inputs. Train on 640 rows, the Cartesian product of ten unsigned
a magnitudes (11–99), four n magnitudes (2–5), two b magnitudes (2 and 7)
and all eight signs. Use 600 updates or 15 passes at 0.03. Divide the
residual by 500 for multiplication and 6 for decrement. Add a sparsity
penalty on active columns, ramping linearly from zero at 25% of the
budget to 0.005 at 75%. Project weights as in the existing units.

* `aligned` replaces the nuisance sign by the sign of n in training only.
  This duplicates rows. `crossed` uses the full factorial. Both retain
  the same row indices, absolute magnitudes, a, n and labels.
* `degree` permits n and the intercept only. For multiplication this is
  a deliberately insufficient input. `factors` permits only a and n for
  multiplication. Suppress omitted coordinates with the identity for
  each operation. Report the effective columns alongside parameter count.
* Fit full-rank FP64 least squares to the crossed training matrix with and
  without a supplied product column. Include exact integer operations.
  The supplied column already performs multiplication.
* Validation uses |n|=6. Both tests have |n|=7–10. `transfer` uses magnitudes
  100–499 for a and 3 or 6 for b. `scale` uses 5000–8999 for a and
  5171 or 8123 for b. Each panel has 768 rows with 12 unsigned a values.
  Repeated degree labels are intentional. Report raw signed, absolute
  and RMS errors, fraction rounded correctly (nearest, ties to even),
  margin `0.5−|prediction−target|` and distance to the nearest half-integer.
  Compare the fitted binary coefficients evaluated as exact fractions to
  FP32 forward arithmetic. Do not infer a real-domain error bound from a
  finite grid. On derivative queries report learned arithmetic on exact
  and predicted operands. Integer rounding is deliberately out of scope
  for some half-integer products. Report this split separately.

### Primary comparisons for A

All scores refer to the anchor at the last update. The first six use
shuffle except where an early order is named. Higher is better on A1–A6.
Lower is better on A7–A9. Other comparisons, including the paired syntax
views, common-block recovery and intermediate weights, are secondary.

| ID | First minus second | Group set and endpoint |
| --- | --- | --- |
| A1 | masked − raw | layout, joint |
| A2 | grammar − masked | layout, joint |
| A3 | tree − grammar | composition, joint |
| A4 | tree − grammar | layout, joint |
| A5 | masked strict − masked shuffle | layout, joint |
| A6 | Small strict − Small shuffle | layout, equivalent derivative |
| A7 | crossed − aligned NMU | scale, raw product absolute error |
| A8 | crossed − aligned NAU | scale, raw decrement absolute error |
| A9 | degree-only − crossed NAU | scale, raw decrement absolute error |

Within the layout panel resample whole mathematical groups separately
within each family. Composition has one stratum. For arithmetic draw
unsigned a levels and unsigned n levels independently with replacement.
Retain all signs and both fixed nuisance magnitudes within each cell.
Draw paired seeds independently of the groups. Use NumPy's default RNG
with seed 430781. A single withheld tree family and four unsigned degree
levels limit the interpretation of these intervals.
