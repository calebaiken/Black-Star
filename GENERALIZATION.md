# What transferred in learning the power rule?

For the later comparison with digit and name masking, grammar constraints,
tree encoders and disjoint compositions, see
[Studies A and E](COMPOSITION_REPORT.md). Their joint endpoint includes
the operation choices. Recovering the operands can succeed even when
the chosen derivative rule is wrong.

## Original Mathematical Transfer experiment

**The same rotary model that read 174 of 180 unseen-degree prompts correctly
generated zero correct derivatives for those prompts.** Giving its predicted
fields to a separately supervised multiplication and addition network recovered
166 of 180 answers. The gain depends on a narrow representation. The same
pipeline scored 0 of 180 on each of renamed variables, reversed addition,
reversed multiplication and rewritten powers.

These are five fits on the **same 36 problems** in each group. Per-seed
variation describes training randomness. It cannot quantify uncertainty over
the distribution of mathematics problems.

## Design and denominators

The [protocol](TRANSFER_PROTOCOL.md) and [data commitment](results/v05/partition_freeze.json)
preceded fitting at `699065d`. We committed evaluation at `b215fc3` and locked
[90 fits](results/v05/training.json) at `71629ef` before publishing the final
seed and [first scores](results/v05/scores.json) at `f37be65`. The final key is
now public. Future tuning needs a new holdout. The [dataset card](DATASET_CARDS.md)
defines the shifts and the [model card](MODEL_CARDS.md) lists the operations
supplied to each condition.

Each decoder sees only `diff a*x**n+b` at training, with one real variable,
positive integer coefficients and nine possible degrees. A separate exact
coefficient-array generator creates targets. A bounded rational Laurent-series
[grader](blackstar/generalization/grading.py) compares predicted and expected
functions. SENTINEL checks a candidate directly against the source expression.
The verifier never sees a target during candidate selection. The generator,
answer grader and source verifier provide distinct checks within one project.

All final endpoints use the **last** checkpoint. A missing, ungradable or
abstained answer counts against all-row accuracy. No gold answer lengths
or teacher-forced prefixes are used during generation. Unless specified,
entries are percentages of mathematically equivalent answers. For A–J,
mean exact match and equivalence agree on the aggregate test. Columns show
training (324), withheld pairs with familiar parameters (36), degrees 12–15
(36), all monomials (504) and the full test (684). ± gives sample SD.
Counts follow seed order 17, 18, 19, 20, 21.

| Route | Train | Pairs | Degrees | Monomials | Test, mean ± SD | Test correct per seed |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A_baseline | 82.10 | 11.11 | 0.00 | 0.95 | 0.70 ± 0.36 | 5, 3, 9, 3, 4 |
| B_rotary | 68.40 | 17.78 | 0.00 | 1.71 | 1.26 ± 0.60 | 13, 7, 5, 5, 13 |
| C_scalar | 67.65 | 11.11 | 0.00 | 1.11 | 0.82 ± 0.41 | 7, 8, 5, 1, 7 |
| D_extract | 86.23 | 22.78 | 0.00 | 2.22 | 1.64 ± 0.55 | 9, 12, 11, 17, 7 |
| E_exact_arithmetic | 100.00 | 100.00 | 96.67 | 41.23 | 30.38 ± 0.99 | 216, 203, 201, 214, 205 |
| F_mlp | 32.78 | 33.33 | 5.56 | 16.07 | 11.84 ± 3.11 | 94, 51, 73, 80, 107 |
| F_nalu | 1.98 | 1.67 | 0.00 | 1.03 | 0.76 ± 0.46 | 2, 5, 6, 3, 10 |
| F_nmu | 98.77 | 100.00 | 95.56 | 70.04 | 51.61 ± 7.77 | 328, 330, 329, 448, 330 |
| G_mlp | 32.78 | 33.33 | 5.56 | 6.67 | 4.91 ± 1.46 | 41, 17, 37, 32, 41 |
| G_nalu | 1.98 | 1.67 | 0.00 | 0.52 | 0.38 ± 0.24 | 1, 3, 3, 1, 5 |
| G_nmu | 98.77 | 100.00 | 92.22 | 32.62 | 24.04 ± 4.08 | 151, 154, 156, 214, 147 |
| H_product | 100.00 | 100.00 | 100.00 | 100.00 | 73.68 ± 0.00 | 504, 504, 504, 504, 504 |
| I_symbolic | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 ± 0.00 | 684, 684, 684, 684, 684 |
| J_hybrid | 100.00 | 100.00 | 96.67 | 41.27 | 30.41 ± 0.95 | 216, 203, 202, 214, 205 |

H and I repeat the same deterministic control in each comparison. H is an
affine fit supplied with the exact multiplication feature, exact input parsing
and rational reconstruction. I calls SymPy. **Only the external symbolic
solver** solved the 180 multi-term, product, composition, nested or new-tree
examples. No claim about symbolic discovery follows from either control.

## Where the error enters

For the degree shift, D labels source tokens as coefficient, exponent,
constant, variable or other. A fixed routine copies and parses the selected
spans. Correct extraction rates were 100%, 97.22%, 97.78% and 100% for those
four fields. A readable record was produced in 179/180 trials. All four
fields were right in 174/180. The ordinary D decoder emitted a canonical
single-term answer in 160/180 trials, with zero correct products and zero
correct decrements. Plausible syntax survived this shift.

| Degree shift | Correct products | Correct decrements | Correct derivatives | Per-seed correct derivatives |
| --- | ---: | ---: | ---: | --- |
| D direct generation | 0 | 0 | 0 | 0, 0, 0, 0, 0 |
| E predicted fields, supplied arithmetic | 174 | 174 | 174 | 34, 35, 36, 36, 33 |
| F exact fields, MLP | 10 | 180 | 10 | 1, 0, 5, 0, 4 |
| F exact fields, NALU | 1 | 43 | 0 | 0, 0, 0, 0, 0 |
| F exact fields, NMU/NAU | 180 | 172 | 172 | 34, 34, 34, 36, 34 |
| G predicted fields, NMU/NAU | 174 | 166 | 166 | 32, 33, 34, 36, 31 |

The table scores single-term coefficients and powers in the emitted
expression. C's separate scalar head rounded to the right decrement in
5/180 cases and the right product in 0/180. For exact fields, raw mean
absolute error on (product, decrement) was (7.389, 0.0189) for the MLP,
(38.374, 0.8465) for the tied NALU and (0, 0.1571) for NMU/NAU.
The integer formatter hides small errors and cannot represent a general
rational result. For G on all 2,520 monomial trials, 1,272 reads were
complete, 1,010 were correct, 822 answers were correct and only 793 had
every field, exact text and verification right together. A wrong offset
can leave the derivative unchanged.

On familiar-syntax degree 6 held out inside the training range, all four
direct decoders failed and E, F with NMU/NAU and G with NMU/NAU reached
100%. On coefficients 401–800, E reached 78.33%, F and G with NMU/NAU only
20%. With the F parser, commuted and reordered expressions each reached
97.78%. The corresponding learned parser in G scored zero. In the separate
paired views of familiar combinations, changing only the additive constant
reduced G from 100% to 69.44%, F from 100% to 65.56% and E from 100% to
97.78%. This is evidence of both parsing and arithmetic sensitivity.

## What verification contributed

J tried direct D generation, G's learned arithmetic, then E's exact arithmetic.
SENTINEL accepted 56, 770 and 214 answers respectively. The independent
answer grader agreed with **1,040/1,040** accepted answers. J abstained on
2,380/3,420 trials. Mean test coverage was 30.41%. Compared with G, the
paired change was +6.37 ± 3.73 percentage points. Compared with E alone, J
answered just one additional trial correctly over all five seeds. Most
benefit came from the supplied operation and restricted readout. A verified
answer does not establish the correctness of a generated explanation or
predict future error rates. See [local use](REPRODUCIBILITY.md).

## Paired Small comparisons

All conditions below start with the same weights within a seed. Each uses
648 AdamW updates of 18 examples, 36 presentations of every row and cosine
decay. Full traces follow the answer terminator. Masked variants replace
some answer supervision with trace supervision. They match the total number
of supervised tokens, with 47,952 answer tokens compared with 94,176 for
mixed. Answer mask uses those same masked answers alone. Extra context,
auxiliary supervision and wall time still differ.

Test and paired changes are mean ± SD, in percent and percentage points
respectively. Forgetting is the peak minus final exact accuracy in percentage
points on 12 fixed easy training probes, measured every 54 updates. Lower
values can also reflect poor initial learning. Seconds are mean measured
training-loop times.

| Condition | Supervised tokens | Train | Pairs | Test | Δ vs mixed | Forgetting | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 94,176 | 50.56 | 13.89 | 0.85 ± 0.43 | — | 1.67 | 8.3 |
| progressive | 94,176 | 26.73 | 5.56 | 0.32 ± 0.12 | -0.53 ± 0.47 | 30.00 | 9.1 |
| replay | 94,176 | 33.89 | 10.00 | 0.70 ± 0.28 | -0.15 ± 0.54 | 11.67 | 8.7 |
| adaptive | 94,176 | 49.88 | 12.22 | 0.85 ± 0.28 | 0.00 ± 0.33 | 3.33 | 8.6 |
| derivation | 275,184 | 77.04 | 23.33 | 1.75 ± 0.29 | 0.91 ± 0.46 | 3.33 | 14.0 |
| intermediate | 249,264 | 69.26 | 18.33 | 1.40 ± 0.40 | 0.56 ± 0.73 | 1.67 | 13.6 |
| derivation_matched | 94,176 | 26.67 | 11.67 | 0.94 ± 0.40 | 0.09 ± 0.42 | 3.33 | 12.8 |
| intermediate_matched | 94,176 | 22.78 | 10.56 | 0.67 ± 0.13 | -0.18 ± 0.56 | 8.33 | 11.7 |
| answer_mask | 47,952 | 17.10 | 7.78 | 0.56 ± 0.38 | -0.29 ± 0.45 | 5.00 | 8.1 |
| noisy | 94,176 | 13.09 | 5.56 | 0.32 ± 0.28 | -0.53 ± 0.27 | 15.00 | 8.8 |
| filtered | 94,176 | 20.62 | 8.33 | 0.50 ± 0.34 | -0.35 ± 0.47 | 1.67 | 9.2 |

The gap subtracts test from full training accuracy. The last column counts
seeds reaching 90% exact match on the 36-example training probe. Unreached
thresholds are censored. The [training manifest](results/v05/training.json)
contains all checkpoints of these learning curves, including level-specific
accuracies, validation losses and actual pass counts.

| Condition | Test correct per seed | Exact test % | Gap, points | Reached 90% |
| --- | --- | ---: | ---: | ---: |
| mixed | 11, 5, 5, 4, 4 | 0.85 | 49.71 | 0 |
| progressive | 2, 3, 1, 3, 2 | 0.32 | 26.41 | 0 |
| replay | 5, 2, 4, 7, 6 | 0.70 | 33.19 | 0 |
| adaptive | 8, 5, 6, 3, 7 | 0.85 | 49.03 | 0 |
| derivation | 13, 14, 9, 11, 13 | 1.75 | 75.28 | 2 |
| intermediate | 7, 12, 8, 13, 8 | 1.40 | 67.86 | 1 |
| derivation_matched | 8, 9, 8, 4, 3 | 0.94 | 25.73 | 0 |
| intermediate_matched | 3, 5, 5, 5, 5 | 0.67 | 22.11 | 0 |
| answer_mask | 6, 3, 1, 2, 7 | 0.56 | 16.54 | 0 |
| noisy | 5, 2, 1, 0, 3 | 0.20 | 12.76 | 0 |
| filtered | 5, 0, 3, 3, 6 | 0.47 | 20.12 | 0 |

* **Scheduling.** Replay reduced mean easy forgetting from 30.00 to 11.67
  points compared with progressive scheduling. Its full-test advantage over
  progressive was 0.38 ± 0.30 points. Mixed retained more easy examples.
  Adaptive and mixed each solved 29 of 3,420 test trials. All eleven
  conditions solved zero examples at degrees 12–15.
* **Additional targets.** Full derivation supervision improved the mean test
  score over mixed by 0.91 ± 0.46 points. At matched total tokens this fell
  to 0.09 ± 0.42 points. Only two full-derivation seeds reached 90% on the
  training probe, at steps 648 and 594. On the degree shift, 81.67% of full
  derivation traces could be parsed, 15% were internally consistent, and
  none were fully correct. A coherent calculation can use the wrong operands.
* **Filtering.** The filter removed 324 of 972 distinct proposed labels and
  replaced failed proposals with the canonical answer. This included a valid
  commuted label in the proposal stream. The mean gain over noisy training
  was 0.18 ± 0.32 points. The clean, single-format mixed control scored higher
  than either. This was a synthetic label-cleaning test with a supplied
  replacement mechanism.

[Full paired tables](results/v05/comparisons.json) retain per-group means,
sample SDs, per-seed measurements and matched differences. In `481d534`
we omitted rounded auxiliary metrics when a head made no numeric prediction.
This changes only derived reporting. Raw counts and model predictions are
unchanged.

## Exploratory follow-up on new degrees

All five NMUs converged to the exact product of a and n. The weight on
the constant one in a multiplicative unit is immaterial. Four of the five
additive units instead approximated the decrement by about
`−0.011 a + 0.964 n − 0.018 b`, with nearly zero bias. Near the middle
of the training distribution the two nuisance terms and the slight
shrinkage of n approximate −1. At high magnitudes or across signs they
do not. Seed 20 came close to weights [0, 1, 0, −1].

We [committed a follow-up](FOLLOWUP_PROTOCOL.md) after this observation
and used fresh degrees 16–21. An independent symbolic check before scoring
found 48 labels with the old variable y for new prompts using u. We retained
both hashes, fixed only those answer symbols at `98d0dc0`, checked all 480
labels and kept the original study untouched. All views reuse 48 base
problems, so comparisons are paired. The following are means over the
same five training seeds. See [full follow-up records](results/v05/followup.json)
for individual values, SDs, weights and paired differences.

**Joint arithmetic recovery, %** requires both raw outputs within 0.5 of
the exact values, given the true input fields. Sign changes apply only
during fitting. The linear control uses a full-rank least-squares fit to
the original training labels in place of the learned additive unit.

| Fit | Canonical | Negative a | Four-digit a | Four-digit b | Equal widths |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen original | 85.4 | 23.3 | 20.0 | 20.0 | 21.7 |
| Vary sign of a | 62.9 | 63.3 | 61.3 | 60.0 | 60.0 |
| Vary sign of b | 77.1 | 3.8 | 0.0 | 64.2 | 76.2 |
| Vary both signs | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 |
| Frozen NMU with linear decrement | 100 | 100 | 100 | 100 | 100 |

For both signs, three seeds solved every arithmetic probe and two solved
none. Training data identified the linear solution. Optimization with the
particular sparse penalty, scaling and parameterization did not reliably
recover it. These tests do not isolate which ingredient caused the failure.

**Joint field extraction, %** comes from four dedicated role readers
trained with 142,560 labeled tokens each and no derivative supervision.
Varied training rotates three orders and x, t and y. New order puts the
offset first and the coefficient last. Equal widths adds a two-digit
offset to the reordered view. Joint combines new order and u.

| Reader | Canonical | Reorder | Commute | New order | u | Equal widths | Joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Causal | 99.2 | 0 | 0 | 0 | 15.4 | 0 | 0 |
| Bidirectional | 83.3 | 0 | 0 | 0 | 0 | 0 | 0 |
| Causal, varied | 68.3 | 45.8 | 90.0 | 27.1 | 10.4 | 0 | 7.9 |
| Bidirectional, varied | 60.0 | 84.2 | 29.2 | 0 | 16.25 | 0 | 0 |

Varying training formats improved specific orders and often hurt the
canonical syntax. All four readers failed when both numbers had the same
width in the reordered view. This motivated a new experiment separating
width from digit identity.

## Can the tagger learn the operand roles when widths change?

After the preceding four readers failed on equal-width operands, we
[registered a new test](WIDTH_PROTOCOL.md) at `33e1f6d`. We paired the
original varied bidirectional reader with five additional conditions,
holding initialization, updates, total role labels and syntax exposure
fixed within seed. [The lock](results/v05/width_training.json) at `16d928e`
preceded release of the [key](results/v05/width.seed) and
[first scores](results/v05/width.json) at `ebb20e5`.

The primary endpoint was recovery of all four fields on `diff b+a*x**n`
with two digits in both a and b, n from 22 to 24. Each seed saw the same
24 prompts. In seed order, counts using the original digits were

* **Fixed** (train on widths 2 and 1 in that order) — 0, 0, 0, 0, 0.
* **Exchange** (also train on widths 1 and 2) — 0, 12, 0, 0, 3.
  The paired change was +12.50 ± 21.65 points.
* **Crossed** (also train on widths 1 and 1, 2 and 2) — 24, 24, 24, 24, 24.
  The paired change from Exchange was +87.50 ± 21.65 points.

When digits were replaced by a single token for role prediction, only
Crossed got any of these parses right. It succeeded on all 120 trials.
For both Crossed readers, exact arithmetic succeeded on all 120 trials.
**Only seed 20** of the frozen NMU/NAU module returned correct derivatives
on these inputs, 24/120 in total.

Across all 1,728 prompts, the following are mean percentages over five
seeds. The four individual fields are coefficient a, exponent n, offset b
and variable v. Exact and NMU are equivalent final derivatives from the
predicted fields with supplied and learned arithmetic, respectively.
A wrong constant can still lead to a correct derivative.

| Training | a | n | b | v | All four ± SD | Exact | NMU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 7.65 | 10.87 | 15.69 | 50.64 | 2.75 ± 0.99 | 2.75 | 1.75 |
| Exchange | 18.55 | 15.56 | 18.40 | 49.33 | 5.79 ± 1.10 | 5.84 | 3.18 |
| Crossed | 28.02 | 26.53 | 31.17 | 54.79 | 13.68 ± 3.18 | 13.85 | 6.10 |
| Fixed, masked | 21.54 | 27.48 | 27.79 | 66.94 | 10.05 ± 3.64 | 10.09 | 5.54 |
| Exchange, masked | 30.09 | 40.36 | 27.89 | 55.00 | 12.18 ± 1.26 | 12.21 | 6.54 |
| Crossed, masked | 46.60 | 58.25 | 44.50 | 62.50 | 25.56 ± 10.56 | 25.87 | 11.04 |

An [additional overlap audit](results/v05/width_overlap.json) explains
why the primary result needs caution. **All 24 primary prompts become
one input** when digit identities are hidden. This input appeared in
Crossed training. No raw prompt repeated. On the 12 familiar patterns
(288 prompts), Crossed parsed 56.18% with digits and 100% with masking.
On 60 unseen patterns (1,440 prompts) this fell to 5.18 ± 4.02% and
10.67 ± 12.67%, respectively. Repeated prompts in a masked cell have
the same predicted tags. Raw and masked models have different inputs.

The masked Crossed reader scored 42.22% on x and 8.89% on unseen z.
All six readers failed on two three-digit operands. When both order
changes were combined only masked Exchange had any successes (0.09%).
Exchange and Crossed matched digit counts by role but differed in prompt
length distribution and diversity. The result supports learning specific
templates. It leaves robust parsing on unfamiliar syntax unresolved.
