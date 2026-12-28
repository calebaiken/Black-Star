# Academy II follow-up · constant learning rates and derivative errors

[Protocol](ACADEMY_FOLLOWUP_PROTOCOL.md) · [Evidence and tables](results/academy_ii_followup/README.md) ·
[Reproduce on CPU](ACADEMY_FOLLOWUP_REPRODUCTION.md) · [Earlier study](ACADEMY_II_REPORT.md)

**Strict ordering still hurt transfer at a constant learning rate.**
On the Small decoder the deficit against shuffling was 6.02 percentage
points in A and 7.60 in B. None of the 180 direct decoder fits earned
a verified answer on the shifted sums and equations or the derivative
grid with larger coefficients on either panel.

**The reader often copied the wrong digits.** Hiding digit identity
raised all-field accuracy from 0% to 100% on the central comparison.
All 48 masked inputs had the same familiar layout. For token patterns
absent from training, this reader achieved just 1.24% and 1.31%.

**A correct rounded answer can hide a biased decrement.** With true
operands the multiplier was exact. Changing how the irrelevant offset
was sampled raised rounded central decrement accuracy from 66.67% to
73.33%. One of five seeds accounts for the entire increase in each
panel. The fitted parameters explain every wrong integer on true inputs.

## Registered results

The protocol required a strictly positive mean difference on A and
then on B. Extraction and decrement met this directional criterion.
The order claim failed in every paired Small run. These are descriptive
results. “pp” means percentage points. The SD and group interval both
refer to the paired difference. The final column gives the differences
for seeds 7 through 11, in order.

The first comparison uses Small at 0.0005515 and the equal-family
parameter score. The other two use 48 derivatives with three-digit
coefficients, degrees 7–9 and offset 3. Digits hides digit identity
from the reader. Crossed varies the offset during decrement training.
The endpoints are complete field extraction and correct rounded
exponent after subtraction of one with the true operands supplied.

| Comparison | Panel | First % | Second % | Δ pp | SD pp | Group 95%, pp | Δ by seed, 7–11 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict − shuffle | A | 0.00 | 6.02 | −6.02 | 1.09 | −12.85 to −1.64 | −7.07, −5.24, −4.89, −7.30, −5.62 |
| Strict − shuffle | B | 0.00 | 7.60 | −7.60 | 0.96 | −14.04 to −3.38 | −9.24, −7.10, −6.95, −7.07, −7.67 |
| Digits − varied | A | 100.00 | 0.00 | +100.00 | 0.00 | +100.00 to +100.00 | +100.00, +100.00, +100.00, +100.00, +100.00 |
| Digits − varied | B | 100.00 | 0.00 | +100.00 | 0.00 | +100.00 to +100.00 | +100.00, +100.00, +100.00, +100.00, +100.00 |
| Crossed − original | A | 73.33 | 66.67 | +6.67 | 14.91 | +6.67 to +6.67 | 0, 0, +33.33, 0, 0 |
| Crossed − original | B | 73.33 | 66.67 | +6.67 | 14.91 | +6.67 to +6.67 | 0, 0, +33.33, 0, 0 |

## What was held out

We reused Academy II’s 480 training prompts and used 84 validation
prompts for learning curves. A separate Python process drew each panel
outside the checkout, before training. It used only the standard library.
A second implementation checked labels, canonical groups, support,
factor crossings and hashes. The generator and ranges were public.
This was procedural blinding without an independent human custodian.

| Per panel | Prompts | Mathematical groups | Distinct targets | Purpose |
| --- | ---: | ---: | ---: | --- |
| Parameter combinations | 167 | 167 | 56 | 46 additions and 96 equations with familiar scalar answers, 25 derivatives with fresh targets |
| Scalar shift | 64 | 64 | 32 | New sums and roots, with a simultaneous change in magnitude |
| Derivative grid | 6,912 | 288 | 288 | 24 representations of each derivative, including order, name and offset changes |

Each panel contains 7,143 prompts and 519 mathematical groups. There
were no repeated groups or derivative targets across A and B, and no
group in common with the original Academy II catalogue. The old external
support was reserved. A and B share 63 scalar targets, structural
templates and the **same fitted models**. B checks sensitivity to the
sample of problems. It does not add five independent training seeds.

The derivative problem is `a*v**n + b` over a real variable with integer
coefficients, degrees and offsets. The target `(a*n)*v**(n-1)` is
independent of the offset. The tasks are dimensionless.
The 288 groups cross 16 coefficient suffixes, two widths and degrees
4–12. Each has three offsets, four layouts and two variable names.
Changing coefficient width also changes magnitude. Only the canonical
x prompt with offset 3 enters direct decoding on this grid. The **central**
component test keeps that syntax and fixes
three-digit coefficients and unseen degrees 7–9. Its 48 groups form
16 suffix blocks with three powers apiece.

[Panel A](results/academy_ii_followup/A/summary.json) and
[panel B](results/academy_ii_followup/B/summary.json) contain every
prespecified estimate. The intervals condition on the five fits. After
averaging seed indicators, we took 5,000 paired group resamples with RNG
seed 71391. Sums travel together. Linear coefficient pairs and roots
are independently resampled and crossed. Parameter derivatives move as
groups. Central comparisons resample suffix blocks. The intervals above
are the 2.5th and 97.5th percentiles. We give sample SD across the five
paired differences separately. Degenerate intervals mean the sampled
blocks gave identical differences, even if individual seeds disagreed.

## Does a fixed rate change the order comparison?

Each decoder saw ten passes over the same 480 examples. For a given
architecture and seed, all orders shared initial tensors, 300 homogeneous
minibatches of 16, within-family order, 22,400 answer labels, AdamW,
gradient clipping, loss normalization and the decoding rule. All scores
use the final weights and a 24-token greedy limit. The longest reference
needed 11 tokens including EOS. Each family's accuracy has weight one
third, regardless of sample count. Failures stay in the denominator.

* **Shuffle** interleaves whole batches. **Strict** uses 100 addition
  batches, 100 equation batches, then 100 derivative batches. **Reverse**
  reverses the order of families.
* **Replay** starts with 75 addition batches, mixes 15 addition and 85
  equation batches, then mixes 10 addition, 15 equation and 100 derivative
  batches. It introduces no extra examples.
* At **0.0005515** every family receives a sum of learning rates of
  0.05515. The total, 0.16545, equals the sum under cosine decay. In the
  strict cosine schedule the three sums are 0.092327, 0.055225 and
  0.017898. **0.001** holds the original starting rate and gives each
  family a sum of 0.1. We checked every applied rate against the schedule.

Each pair below is panel A / B, in percent except the signed difference
in percentage points. [Per-seed curriculum records](results/academy_ii_followup/tables/curriculum.csv)
include the family scores, literal matches and outcome counts.

| Decoder | Rate | Shuffle | Strict | Replay | Reverse | Strict − shuffle, pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Small | 0.0005515 | 6.02 / 7.60 | 0.00 / 0.00 | 6.42 / 6.67 | 2.17 / 1.74 | −6.02 / −7.60 |
| Small | 0.001 | 6.70 / 7.32 | 0.14 / 0.27 | 6.06 / 6.64 | 2.90 / 2.32 | −6.55 / −7.05 |
| Small | Cosine | 6.35 / 5.96 | 2.03 / 2.60 | 5.82 / 5.40 | 1.01 / 2.53 | −4.31 / −3.36 |
| Nano | 0.0005515 | 7.05 / 6.74 | 0.07 / 0.87 | 6.62 / 7.68 | 2.61 / 1.74 | −6.98 / −5.87 |
| Nano | 0.001 | 6.41 / 6.68 | 0.41 / 0.74 | 5.17 / 5.58 | 2.75 / 1.88 | −6.00 / −5.94 |
| Nano | Cosine | 7.18 / 6.00 | 0.00 / 0.53 | 4.77 / 4.42 | 2.09 / 2.16 | −7.18 / −5.47 |
| Rotary | 0.0005515 | 6.92 / 7.22 | 0.27 / 0.87 | 6.43 / 6.45 | 2.46 / 2.75 | −6.65 / −6.35 |
| Rotary | 0.001 | 5.63 / 5.74 | 0.00 / 0.80 | 5.48 / 5.09 | 2.17 / 2.03 | −5.63 / −4.94 |
| Rotary | Cosine | 5.26 / 5.39 | 0.14 / 0.21 | 5.47 / 4.97 | 2.45 / 1.59 | −5.11 / −5.18 |

Strict trailed shuffle in all 45 paired comparisons within each panel
(three architectures × three profiles × five seeds). The Small strict
minus shuffle contrast at the matched constant rate was 1.71 pp more
negative than with decay in A and 4.24 pp more negative in B. The
conditional intervals for these changes were [−5.51, +1.58] and
[−8.65, −0.73] pp. Rate decay alone cannot explain the deficit. Recency,
gradient history and optimizer state still differ between orders.
At the matched rate, replay's small advantage over shuffle in A reversed
in B. [All contrasts](results/academy_ii_followup/tables/contrasts.csv)
include paired differences at both constant rates.

### Retention

For Small at 0.0005515, these are mean **validation** peaks and final
accuracies (%) and mean peak-to-final drops (pp), computed within each
seed. Validation was every 25 updates. The last column gives the separate
parameter derivative test accuracy (%).

| Order | Add peak | Final | Drop | Equation peak | Final | Drop | Test power A / B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | 11.25 | 8.12 | 3.12 | 11.25 | 10.00 | 1.25 | 0.80 / 1.60 |
| Strict | 10.62 | 0.00 | 10.62 | 13.75 | 0.00 | 13.75 | 0.00 / 0.00 |
| Replay | 11.25 | 9.38 | 1.88 | 13.75 | 10.62 | 3.12 | 0.00 / 0.80 |
| Reverse | 10.00 | 8.12 | 1.88 | 11.88 | 0.00 | 11.88 | 0.00 / 0.00 |

Strict Small peaked on addition at update 100 in every seed. Mean
accuracy fell from 10.625% there to 0.625% at 125. The strict schedule
then left 200 updates after the last addition and 100 after the last
equation. Replay reduced the drop by 8.75 pp for addition and 10.625 pp
for equations. Final loss minus minimum was also lower by 1.196 and 1.838
respectively. Power validation accuracy stayed at zero for strict Small.
A zero drop at that floor provides no evidence of retention.

### When did practice stop?

An [exploratory schedule audit](results/academy_ii_followup/order_audit.json)
reconstructed every order from the five frozen banks using only the
standard library. It matched the ordered batch digests on all 180
decoder fits. For each of the 120 fixed-rate fits, the digest of the
logged rates also matched 300 copies of the specified constant.

These are mean elapsed updates at the end of training, first since any
batch of the family, then since the last presentation of each individual
training prompt. We averaged over the five schedules for each order.
All architectures and rate policies used these same orders.

| Order | Add family | Equation family | Power family | Add prompt | Equation prompt | Power prompt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | 1.2 | 3.0 | 1.0 | 25.10 | 27.27 | 24.46 |
| Strict | 200 | 100 | 0 | 207.88 | 108.03 | 7.98 |
| Replay | 12.6 | 10.0 | 0 | 92.91 | 62.75 | 9.41 |
| Reverse | 0 | 100 | 200 | 7.88 | 108.03 | 207.98 |

Strict and reverse used **the very same equation batches at steps
101–200**, with the same rate at each step. Each entry below counts
fits that still solved at least one of 32 validation equations.
There are 15 fits in each row, three architectures and five paired seeds.
The counts describe a shared validation set and exclude both test panels.

| Rate | Order | Step 200 | 225 | 250 | 275 | 300 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.0005515 | Strict | 15 | 5 | 0 | 0 | 0 |
| 0.0005515 | Reverse | 15 | 0 | 0 | 0 | 0 |
| 0.001 | Strict | 15 | 2 | 0 | 0 | 0 |
| 0.001 | Reverse | 15 | 0 | 0 | 0 | 0 |
| Cosine | Strict | 15 | 13 | 6 | 4 | 4 |
| Cosine | Reverse | 15 | 5 | 5 | 3 | 3 |

All 60 fixed-rate fits fell to zero by the check at step 250. They
were also at zero at 275 and 300. At step 225, elapsed time alone
did not predict which fits still got an answer right. The preceding
block, following block and optimizer state all differ. This comparison
cannot identify which of these caused the loss. The record includes
the validation losses and paired changes by architecture and rate.

### Direct decoder failures

These are repeated predictions across the 180 decoder fits, with one
prompt per group in each fit. “Exact” is included in “Verified”, which
uses the independent rational-polynomial grader. Unsupported responses
are unverified and kept separate from definite mismatches.

| Panel | Split | Outputs | Exact | Verified | Wrong | Unsupported | Invalid | No EOS | Abstain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Parameter | 30,060 | 1,492 | 1,492 | 23,326 | 3,469 | 1,498 | 275 | 0 |
| A | Scalar shift | 11,520 | 0 | 0 | 9,298 | 1,318 | 767 | 137 | 0 |
| A | Derivative grid | 51,840 | 0 | 0 | 46,918 | 1,176 | 3,292 | 454 | 0 |
| B | Parameter | 30,060 | 1,447 | 1,447 | 23,236 | 3,584 | 1,529 | 264 | 0 |
| B | Scalar shift | 11,520 | 0 | 0 | 9,219 | 1,395 | 808 | 98 | 0 |
| B | Derivative grid | 51,840 | 0 | 0 | 47,079 | 1,150 | 3,228 | 383 | 0 |

The training answer vocabulary covers 1,485 of 1,492 successes in A
and 1,393 of 1,447 in B. Sampling a training answer given the true
family would already give 5.21% expected macro accuracy on these
parameter sets. That control receives extra routing information.
In an exploratory count, the remaining 7 and 54 successes covered just
4 and 8 of the 25 parameter derivatives, respectively.

A second bounded symbolic calculation confirmed every acceptance
and reported no disagreements. It declined 18 primary mismatches in A
and 32 in B. A post-study integer check at x = 1 gave a counterexample
for each of these 50 outputs. No primary grades changed.

### How much did the assignment to individual prompts matter?

The [answer audit](results/academy_ii_followup/answer_audit.csv)
recounted all 186,840 direct responses after scoring. It asks how
many **literal** matches we would expect after randomly reassigning
each fit's own outputs within panel, split and family. This keeps
the model's choice of strings, their frequencies and every failure.
We calculated the exact expectation over all permutations. No
responses were resampled or fed back to the models.

For Small at 0.0005515, each entry gives A / B. Accuracy and expectation
are equal-family means in percent. Excess is observed minus expected
in percentage points. The last column counts responses that matched
**any** target in the same family out of 835 parameter responses per
order and panel (167 prompts × five fits).

| Order | Observed % | Reassigned % | Excess pp | Eligible responses |
| --- | ---: | ---: | ---: | ---: |
| Shuffle | 6.02 / 7.60 | 5.32 / 5.18 | +0.70 / +2.43 | 663 / 645 |
| Strict | 0.00 / 0.00 | 0.01 / 0.03 | −0.01 / −0.03 | 2 / 3 |
| Replay | 6.42 / 6.67 | 5.20 / 5.27 | +1.22 / +1.40 | 644 / 652 |
| Reverse | 2.17 / 1.74 | 0.93 / 1.01 | +1.24 / +0.72 | 148 / 161 |

For example, all 480 of shuffled Small's equation responses in A
belonged to the set of eight possible roots. Reassignment would give
60 matches in expectation. It actually solved 62. Strict emitted
none of the eight roots in A and just one eligible root in B.

For strict minus shuffled, the gap after subtracting each order's
expectation was −0.71 pp in A and −2.45 pp in B (paired SD 0.88 and
0.79 pp). Much of the original gap survives reassignment because
strict so rarely emitted a string that could be correct. The excess
can reflect surface cues and sampling variation. This exploratory
calculation neither identifies a cause nor tests significance. Across
all decoder fits, no scalar-shift response matched even another label
in its own family. On the large derivative grid 21 and 3 outputs
matched another group's label in A and B.

## Where did operand extraction fail?

The four readers predict a role for each token. A fixed copier reads
the original characters from the chosen positions. **Canonical** sees
one layout in training. **Varied** sees three orders in x and t.
**Digits** sees those six variants with all digits represented as zero.
**Classes** also maps lowercase single-letter variables to x. Both masks
act during training and prediction. None of the readers receives
calculus answer labels. All four outputs must be readable to execute
the operation, including the unused offset.

The next table uses **all** representations. Each percentage covers
6,912 prompts × five seeds per panel. The two numbers are A / B.
“All fields” checks copied values. “All tags” also checks that the
right characters supplied them. Repeated digits can hide span errors.

| Reader | Readable | Coefficient | Exponent | Offset | Variable | All fields | All tags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical | 24.64 / 22.99 | 1.02 / 1.26 | 5.10 / 5.61 | 12.55 / 14.72 | 50.00 / 50.00 | 0.71 / 0.88 | 0.71 / 0.88 |
| Varied | 26.61 / 26.36 | 0.82 / 1.07 | 2.25 / 3.06 | 22.54 / 22.17 | 50.00 / 50.00 | 0.45 / 0.64 | 0.45 / 0.64 |
| Digits | 39.03 / 39.03 | 8.23 / 8.24 | 17.59 / 17.60 | 21.84 / 21.57 | 58.61 / 58.61 | 6.73 / 6.79 | 6.67 / 6.67 |
| Classes | 55.83 / 55.83 | 11.89 / 11.89 | 25.38 / 25.40 | 14.48 / 13.73 | 100.00 / 100.00 | 11.79 / 11.88 | 11.67 / 11.67 |

On the central 48 × five trials, **varied** returned four readable
fields 240 times in A and 239 times in B. It tagged every true exponent
digit as a coefficient digit. Both coefficient and exponent were wrong
throughout. Supplying the true value of either field alone rescued zero
answers. Canonical achieved 0/240 and 2/240 complete field matches.
Both masked readers achieved 240/240 exact tag sequences on each panel.

### Can the reader use a remembered layout?

The [input audit](results/academy_ii_followup/diagnostics.json.gz)
found six transformed training strings for Digits and three for Classes,
each with consistent tags. A table lookup could solve the whole central
test after masking. The full factorial study separates seen and unseen
sequences. “New” is relative to each reader's own token transformation.

| Reader | Distinct test sequences | Seen views / 6,912 | All fields on seen | All fields on new A / B | Exact tags on new A / B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Canonical | 6,912 | 0 | — | 0.71 / 0.88% | 0.71 / 0.88% |
| Varied | 6,912 | 0 | — | 0.45 / 0.64% | 0.45 / 0.64% |
| Digits | 64 | 384 | 100% | 1.24 / 1.31% | 1.18 / 1.18% |
| Classes | 32 | 768 | 100% | 0.77 / 0.86% | 0.625 / 0.625% |

An [exploratory recount by layout](results/academy_ii_followup/pattern_audit.json)
independently located source characters and checked all **277,480** field
records, including the parameter controls. Both panels have exactly the
same sets of masked inputs. For each fit, identical masked inputs always
gave identical tags within and across panels. Differences in the accuracy
of copied values can still arise when different digits occupy those positions.

* **Digits** got every tag right on just one of 62 new layouts, the
  canonical expression with x renamed to y. Only seeds 9 and 11 did so.
  This accounts for all 384 exact tag matches on new inputs per panel.
  Another 22 and 42 views had correct values despite wrong tags.
* **Classes** got every tag right on just one of 30 new layouts, the
  commuted expression with a three-digit coefficient, one-digit power
  and three-digit offset. Only seed 9 did so. It accounted for all 192
  matches per panel. Another 44 and 72 correct readings hid tag errors.
* Giving each new layout equal weight gives **2/310** and **1/150**
  exact tag matches across five fits, respectively. A lookup returning
  memorized roles on known patterns and abstaining elsewhere would
  already achieve 384/6,912 and 768/6,912 exact tag matches overall.

Among the masked readers, **all** four-digit coefficient successes
had at least one incorrect token role. No reader got every field right
on any two-digit exponent or either withheld layout. For Digits,
renaming x to y reduced complete extraction by 9.02 / 9.13 pp. Hiding
names too left the rate unchanged under renaming. With Classes,
normalized answers after exact arithmetic agreed across the renaming
in 47.78 / 48.89% of pairs. Both were correct in only 11.79 / 11.88%.
Consistent errors can dominate an invariance measurement.

### Which repairs helped?

The first four columns count **additional correct answers** after fixing
one field and applying exact arithmetic, with 34,560 trials per panel.
Each repair starts again from the raw prediction. The final two columns
count derivative–seed pairs with every field correct in at least one
or all 24 representations, out of 1,440. No predictions were repaired
before grading.

| Reader | Coefficient | Exponent | Offset | Variable | Any view | All 24 views |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical | 320 / 291 | 16 / 15 | 13 / 11 | 10 / 32 | 245 / 303 | 0 / 0 |
| Varied | 150 / 137 | 0 / 0 | 0 / 3 | 62 / 91 | 152 / 215 | 0 / 0 |
| Digits | 2,051 / 2,030 | 117 / 99 | 0 / 0 | 395 / 402 | 502 / 516 | 0 / 0 |
| Classes | 4,110 / 4,090 | 34 / 4 | 0 / 0 | 0 / 0 | 502 / 516 | 0 / 0 |

Fixing the coefficient yielded the most rescues for each reader. The
low returns from fixing only the exponent reflect how often several
roles failed together. On the degree/offset exchange with the same digit
multiset, Digits got both readings right in 15% of pairs in each panel.
The marginal changes were only +0.26 / −0.10 pp. The near-zero rate
change conceals many pairs with two errors.

### End-to-end execution

These percentages use the same 34,560 trials per reader and panel.
**Exact after copy** isolates extraction (E). **True** supplies operands
to the learned operators (N). **Copy** gives them the learned reader's
outputs (J). Linear uses the original learned multiplier with an affine
least-squares decrement. [All eight E/N/J combinations](results/academy_ii_followup/tables/readers.csv)
are retained, including coincident errors.

| Reader | Exact after copy | True + original | Copy + original | True + crossed | Copy + crossed | Copy + linear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical | 0.71 / 0.88 | 47.69 / 47.62 | 0.68 / 0.76 | 59.38 / 59.33 | 0.69 / 0.80 | 0.71 / 0.88 |
| Varied | 0.45 / 0.64 | 47.69 / 47.62 | 0.42 / 0.53 | 59.38 / 59.33 | 0.42 / 0.55 | 0.45 / 0.64 |
| Digits | 6.73 / 6.79 | 47.69 / 47.62 | 5.68 / 5.71 | 59.38 / 59.33 | 5.98 / 6.00 | 6.73 / 6.79 |
| Classes | 11.79 / 11.88 | 47.69 / 47.62 | 9.33 / 9.39 | 59.38 / 59.33 | 9.74 / 9.78 | 11.79 / 11.88 |

Across the four readers, the following counts separate failures of
one stage from failures of both. Each row covers 138,240 predictions
per panel, including repeated views and fits. The same numerical
prediction on true operands is reused for each reader. Counts are A / B.

| Arithmetic | Both tests failed (000) | Only N worked (010) | Only E worked (100) | E, N and J worked (111) |
| --- | ---: | ---: | ---: | ---: |
| Original | 71,088 / 71,104 | 60,351 / 60,162 | 1,232 / 1,312 | 5,569 / 5,662 |
| Crossed | 55,177 / 55,171 | 76,262 / 76,095 | 983 / 1,053 | 5,818 / 5,921 |
| Linear | 0 / 0 | 131,439 / 131,266 | 0 / 0 | 6,801 / 6,974 |

All four other combinations had zero counts. No two errors cancelled
to produce a correct derivative. Every joint success also had all four
fields correct, including the unused offset. This is an observation on
these panels. The scorer allows a right answer with a wrong offset.

The crossed heads achieved 59.38 / 59.33% with true inputs. With the
Classes reader their joint rate was 9.74 / 9.78%. On the central slice
Digits gave them exactly the right operands, so the resulting 73.33%
was limited by arithmetic alone. Changing just the offset to 314 cut
all-field accuracy for that reader to zero, while the crossed heads
still achieved 60% with supplied operands. The route, role labels,
copying, choice of operations, rounding and renderer are supplied.
These interventions measure execution of an assigned rule. They provide
no evidence that the models chose or discovered the power rule.

## What caused the wrong integers?

With all inputs supplied, the product head targets `a*n` and the additive
head targets `n−1`. The model learns each from 320 scalar training rows
with magnitudes 1–32, both signs and degrees 2–6. The heads have separate
parameters and training streams but share a norm clip. In the original
decrement stream each pair always appears with the same offset. In the
crossed stream it appears five times each with −3, 0 and 3. The first two
coordinates, target, batch position, initialization and product data are
paired. The third input is irrelevant to the true operation. The magnitude
of the offset changes well beyond training in the 314 stress test.

Let `p` be the FP32 output, `r` the exact rational evaluation of the same
stored binary weights and `y` the target. The identity

`p − y = (r − y) + (p − r)`

separates **error in the fitted function** from **forward roundoff**.
A third operation rounds to the nearest integer, with ties to even. The
margin `0.5 − |p − y|` is positive for a guaranteed hit and negative for a
miss. “Near edge” counts absolute margins at most 0.05.

The count of trials is per panel across five seeds. Other cells give
A / B. The 864 unique triples per seed each contribute just once to
“All triples”. The familiar, central and stress rows are diagnostic
subsets or separate controls. [Numerical records](results/academy_ii_followup/tables/arithmetic.csv)
retain signed errors, margins, weight terms, ties and rescues.

| Inputs | Decrement | Trials | Rounded hits | Mean abs. error | Min. margin | Near edge | Max. roundoff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar format | Original | 125 | 125 / 125 | 0.1489 / 0.1489 | 0.0245 / 0.0222 | 5 / 5 | 5.24e-07 / 5.48e-07 |
| Familiar format | Crossed | 125 | 120 / 120 | 0.1529 / 0.1529 | −0.0353 / −0.0372 | 5 / 5 | 4.69e-07 / 4.90e-07 |
| Central | Original | 240 | 160 / 160 | 0.3622 / 0.3613 | −0.2245 / −0.2239 | 46 / 46 | 8.33e-07 / 8.24e-07 |
| Central | Crossed | 240 | 176 / 176 | 0.3511 / 0.3503 | −0.2672 / −0.2667 | 35 / 36 | 9.31e-07 / 9.39e-07 |
| Central, b = 314 | Original | 240 | 0 / 0 | 3.0126 / 3.0116 | −4.5606 / −4.5603 | 0 / 0 | 7.53e-07 / 7.65e-07 |
| Central, b = 314 | Crossed | 240 | 144 / 144 | 0.8159 / 0.8152 | −1.2864 / −1.2863 | 6 / 5 | 9.50e-07 / 9.61e-07 |
| All triples | Original | 4,320 | 2,060 / 2,057 | 1.1654 / 1.1650 | −5.0448 / −5.0445 | 295 / 297 | 1.49e-06 / 1.42e-06 |
| All triples | Crossed | 4,320 | 2,565 / 2,563 | 0.5485 / 0.5485 | −1.7444 / −1.7443 | 293 / 296 | 1.77e-06 / 1.75e-06 |

For each panel the original head got **16, 48, 32, 16, 48** of 48
central decrements correct by seed. The crossed head got **16, 48, 48,
16, 48**. No raw learned decrement exactly equaled its target on the
true factorial triples. Every hit required rounding. There were no
half-ties. Using exact fractions for the same stored weights changed
zero integer decisions on those inputs. On the 25 parameter derivative
controls, crossing the offsets reduced rounded accuracy from 100% to 96%.

The fitted decrement error before forward roundoff is

`w_a*a + (w_n−1)*n + w_b*b + (w_1+1)`.

All fitted degree weights were below one. All original offset weights
were negative. At seed 7, panel A, the original mean central terms were
+0.143, −1.409, −0.041 and +0.779. Raising b from 3 to 314 changed
the third term to −4.243. With true operands the five original heads
then failed every central case. The crossed version still failed all
48 at seeds 9 and 10. The rank-four least-squares control, fitted only
to the primitive training data, achieved 100% rounded accuracy with
true operands on both panels.

### Does the failure depend on the number of digits?

The same 16 suffixes occur at both coefficient widths in each panel.
Holding the canonical x syntax and b = 3 fixed gives these counts out
of **240** per row per panel. Each entry is A / B across the five seeds.
The two reader columns count complete extraction. The next two columns
count correct decrements with the true inputs. The final column requires
a correct derivative after combining the Digits reader and crossed units.

| Digits in a | Degrees | Canonical reader | Digits reader | Original | Crossed | Digits + crossed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 4–6 | 222 / 213 | 240 / 240 | 240 / 240 | 240 / 240 | 240 / 240 |
| 3 | 7–9 | 0 / 2 | 240 / 240 | 160 / 160 | 176 / 176 | 176 / 176 |
| 3 | 10–12 | 0 / 0 | 0 / 0 | 96 / 96 | 96 / 96 | 0 / 0 |
| 4 | 4–6 | 23 / 88 | 0 / 0 | 112 / 112 | 144 / 144 | 0 / 0 |
| 4 | 7–9 | 0 / 0 | 0 / 0 | 193 / 192 | 192 / 192 | 0 / 0 |
| 4 | 10–12 | 0 / 0 | 0 / 0 | 192 / 192 | 128 / 127 | 0 / 0 |

At three digits, moving from degrees 4–6 to 7–9 left masked extraction
perfect. Every resulting failure came from the decrement. Moving to
two-digit powers broke extraction even when the decrement would have
worked. The original arithmetic unit got more answers right on the
larger coefficients at degrees 10–12. This reversal is possible because
errors in different weight terms can compensate. The input changes
link width with magnitude and degree with novelty.

### Exhaustive arithmetic check

For each of the ten learned systems, a second check enumerated the
full 4,320 supported triples, including both samples. This is a finite
calculation on **the same fitted weights**. All products were exact in
FP32. Every multiplier had first three weights [1, 1, 0], the fourth
input was 1, and all true products were below 2²⁴. The
[forward error enclosure](results/academy_ii_followup/README.md#arithmetic-diagnostics)
resolved all 43,200 decrement decisions. The largest radius was under
6.50 × 10⁻⁶. Batched and individual evaluation and exact rational
rounding agreed on every integer in this domain.

### Exploratory checks after both scores

**Did irrelevant inputs change the predicted exponent?** An
[integer calculation](results/academy_ii_followup/arithmetic_audit.json)
checked the distance to the boundary of the nearest integer, including
incorrect integers. The enclosure stayed inside one rounding interval
in all 43,200 cases. This stronger check supports comparing rounded
values even when both are wrong.

In the same finite domain, increase a by 1,800 at fixed n and b, or
change b at fixed a and n. The decrement should stay constant in either
case. The table counts pairs across five fits per condition. A gain
moves from wrong to right and a loss moves from right to wrong.

| Change | Unit | Pairs | Integer changed | Gained | Lost | Changed between wrong values |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| a + 1,800 | Original | 10,800 | 5,117 | 1,899 | 1,511 | 1,707 |
| a + 1,800 | Crossed | 10,800 | 4,339 | 1,602 | 2,577 | 160 |
| b from 3 to a digit in 4–9 | Original | 7,200 | 146 | 136 | 10 | 0 |
| b from 3 to a digit in 4–9 | Crossed | 7,200 | 9 | 9 | 0 | 0 |
| b from 3 to 314 | Original | 7,200 | 6,960 | 0 | 4,721 | 2,239 |
| b from 3 to 314 | Crossed | 7,200 | 3,505 | 323 | 2,142 | 1,040 |

These changes shift the fitted decrement by exactly `1800*w_a` or
`(b_new−3)*w_b` before forward roundoff. The first shift ranged from
+0.158 to +1.048 for original fits and from +0.126 to +0.875 for
crossed fits. Changing only a altered 47.38% and 40.18% of the rounded
exponents, respectively. A higher accuracy at a larger coefficient
can therefore coexist with substantial dependence on that coefficient.

**Did deleting a term repair the learned function?**
Setting the learned term for a or b to zero tests dependence on variables
that a correct decrement ignores. The table counts rounded hits using
exact binary parameter values for the full support above. Each row has
21,600 input–model pairs. No fit was changed or selected.

| Decrement | Unchanged | Drop a | Drop b | Drop both | Gained / lost dropping b |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 10,288 | 9,280 | 15,459 | 14,400 | 5,309 / 138 |
| Crossed | 12,821 | 13,120 | 14,607 | 14,880 | 2,142 / 356 |

The original coefficient term sometimes compensated for other bias.
Deleting it alone lost 2,439 hits and gained 1,431. Removing both
irrelevant terms still left errors in the exponent weight and intercept.
[Term counts](results/academy_ii_followup/sensitivity.json) include
the offset-3 and offset-314 strata.

Misread spans can create inputs outside the certified range. Across the
distinct copied triples per fitted unit (59,354 evaluations in A and
59,138 in B), one FP32 decrement changed the rounded integer relative
to exact arithmetic. This was a half-tie, used once by Varied with
the crossed head at seed 7 in B. The reader had copied a four-digit
exponent. Both resulting powers exceeded the supported range and were
incorrect. [Tracing the change](results/academy_ii_followup/precision_trace.json)
back to the reader found no change to final success.

## Training cost and repeatability

The 210 fits ran sequentially in separate processes on Linux x86-64,
with PyTorch 2.16.0+cpu, Python 3.12.14, one thread and FP32. The initial
[three-step check](results/academy_ii_followup/smoke.json) restored both
checkpoints. The full sweep took **44 min 37 s** including startup,
validation and checkpoint work. Training loops took 1,853.6 s in total.
Peak memory below is the largest reported worker peak. Whole-machine
memory and Windows performance are unmeasured.

| Model | Fits | Parameters | Median training s/fit | Median presentations/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 60 | 122,240 | 2.74 | 1,754 | 342.1 |
| Original Nano | 60 | 1,049,472 | 14.25 | 337 | 371.2 |
| Rotary Nano | 60 | 1,038,674 | 13.02 | 369 | 386.6 |
| Role reader | 20 | 89,925 | 1.83 | 2,618 | 322.2 |
| Product and decrement | 10 | 8 | 0.33 | 29,498 | 311.1 |

A presentation is one decoder example, one tagged prompt or one scalar
operation. Throughputs are descriptive within rows. Each reader received
62,400 supervised token labels in 4,800 presentations. Each pair of heads
received 4,800 examples per operation. The linear control is separate.
All 63,000 updates completed. The [training audit](results/academy_ii_followup/training_audit.json)
checked 420 checkpoint files. For the 45 cells also run in Academy II,
the histories and both sets of model tensors matched the old records.

First prediction runs took 233.9 and 227.1 seconds inside the
prediction loops including reloads. Grading took 37.4 and 35.8 seconds.
The largest recorded grading process used 457.4 MiB. Timings vary with
system load. All 434 external key, question and prediction files passed
SHA-256 checks. A [separate standard-library recount](results/academy_ii_followup/recount.json)
matched every paired primary difference using literal decoder answers,
independent field extraction from the central prompts and integer
division for nearest-even rounding. It cannot validate algebraic variants.

An [integer replay of the group analysis](examples/check_academy_intervals.py)
reconstructed the resampling groups from question text and used the
registered NumPy random stream. It counted hits in a common denominator
and interpolated sorted ranks directly. All five seed values, means,
sample SDs and interval endpoints agreed within 10⁻¹² for all 92
estimates and 138 contrasts across the two panels. This checks the
calculation conditional on the same draws and fits.

The [seed-11 repeat](results/academy_ii_followup/repeat.json) ran all
42 fits again in 554.5 seconds from a clean export of `15cacbc`. All
initializations, histories, exposures, rates and best and last model
tensors matched. All best files matched byte for byte. None of the last
files matched byte for byte. [Comparing all restart fields](results/academy_ii_followup/restart_check.json)
after excluding only seconds and throughput found no discrepancies in
the model, optimizer, scheduler, remaining log or RNG state.

For a separate [prediction repeat](results/academy_ii_followup/reanalysis.json),
we exported `4a35ba5`, extracted both original archives, regenerated
both panels from their keys and ran inference from the archived weights.
All 215 prediction files per panel matched byte for byte. Inventories,
scores, group intervals and paired differences matched on A and B.
The [PowerShell checks](ACADEMY_FOLLOWUP_REPRODUCTION.md) ran on Linux.
Regrading from the saved outputs without loading checkpoints reproduced
both compressed score files, all four CSVs and the numerical diagnostics
byte for byte. Only grading time and peak memory differed in the two
summary files. Repeating the same code tests reproducibility on this runtime.

### Clean repeat of the entire study

We also [refit all 210 models](results/academy_ii_followup/refit/comparison.json)
from an export of `b4fbecf`, the last commit before the full training
records and test scores entered Git. With `PYTHONHASHSEED=314159` the
[second sweep](results/academy_ii_followup/refit/training_audit.json)
completed all 63,000 updates in 44 min 09 s, with a peak worker size of
385.4 MiB. It skipped no fits. Both the original and repeated training
used the same CPU software environment.

| What was compared | Result |
| --- | --- |
| Initial tensors, exposures, learning rates and histories | 210 of 210 matched for each check |
| Best and final model tensors | 420 of 420 matched |
| Best and final checkpoint files | All 210 best files matched byte for byte. All 210 final files differed. |
| [Final restart contents](results/academy_ii_followup/refit/restart_check.json) excluding seconds and throughput | All 210 matched, including optimizer, scheduler, RNG and remaining log fields |
| Regenerated holdouts and fresh predictions | Both question files and all 430 raw prediction logs were byte-identical |
| Grading | Both compressed scores, all primary and paired results, the linear control and numerical diagnostics agreed |

The curriculum CSV differed only in training times and peak memory.
The other three primary CSVs were byte-identical. Manifest hashes
changed with the timing records. The fresh predictions also passed the
separate literal, layout, reassignment and interval checks. The repeats
add no new training seeds or held-out groups to the scientific comparisons.

### Order of evidence

| Step | Git commit |
| --- | --- |
| Base Academy II and original records | `99cc2eb` |
| External commitments and five fixed batch banks | `8b04df4` |
| Preregistration before fitting | `0cfd202` |
| Study training code | `e7f0c5d` |
| Paired primary scorer before panel access | `ec2054e` |
| Completed training lock | `6be045a` |
| A first scores, preserved before opening B | `38d8d74` |
| B first scores with the same models and scoring code | `a088255` |
| Recount, auxiliary checks and tables | `15cacbc` |
| Exploratory checks and precision trace | `7c6baaf`, `6049ad1` |
| Reassignment and interval checks | `2244e92`, `e0d52a2` |
| Full refit from `b4fbecf` and comparison with the first results | `7f4f62f` |

[Additional diagnostics](results/academy_ii_followup/supplement.md)
were specified during training, before panel access. The term deletions,
concentration of derivative hits, integer witnesses, analysis of last
practice times, recount by unique layout and copied-input precision
trace followed both sets of scores. The full-support pairs,
nearest-integer certificates and within-family answer reassignment
were also added after scoring.
Keys and raw logs belong in the external archive. Future tuning needs
new holdouts.

## Next discriminating tests

1. Hold final practice lags fixed with a common interleaved final block.
   Measure retention just before and after it. This can separate earlier
   order effects from how long a skill went unused.
2. Reserve token patterns **after** masking both names and digits. Include
   a memorized position lookup, a grammar-based reader and exact token-span
   scoring on unseen layouts. Vary width and magnitude separately where possible.
3. Sample signed coefficients and offsets independently. Compare the
   learned decrement to least squares and a degree-only input control.
   Keep the operation labels and update budget fixed. Require small raw
   residuals as well as correct rounding across new seeds and magnitudes.
