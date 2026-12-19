# Academy II · what transferred?

**Strict ordering hurt the Small decoder on each paired seed.** Practice
with equivalent expressions improved agreement much more than correctness.
A dedicated multiplication unit transferred to new powers when given the
operands. The learned reader seldom extracted those operands correctly.

The [protocol](ACADEMY_II.md) fixes the hypotheses. The
[PowerShell guide](ACADEMY_II_REPRODUCTION.md) covers installation, reruns
and artifact checks. This is a research branch based on `b642be8`. The
ten [historical files](results/academy_ii/history.json) are unchanged.

## What counted as an observation?

The 480 training prompts represent 400 mathematical groups and 120
canonical answers. The 576 public primary prompts represent 536 groups
and 360 answers. Their 416 paired views contribute no additional primary
observations. The external sample has 108 anchors, 57 distinct answers
and 180 paired views. It was generated separately and opened after the
[63-fit lock](results/academy_ii/training.json) at `fd9758e`. The sampler
and ranges were known. There was no independent external custodian.

Each decoder saw exactly ten visits per training problem in 300 updates.
The main comparison permuted the same homogeneous batches with identical
initial tensors within architecture and seed. Results use update 300.
The primary metric is the mean of **three family accuracies** on 200
held-out parameter combinations. Every scalar answer there appeared in
training. All 40 power targets are novel. The separate target-disjoint
test contains 150 prompts, 110 groups and 54 novel answers.

## Ordering, retention and representation

| Parameter accuracy, % | Shuffle | Strict | Replay | Reverse |
| --- | ---: | ---: | ---: | ---: |
| Small | 7.34 | 2.31 | 6.25 | 2.78 |
| Original Nano | 7.85 | 0.28 | 5.95 | 2.14 |
| Rotary Nano | 7.12 | 0.00 | 5.90 | 2.43 |

Small strict minus shuffle was **−5.02 percentage points**. Differences
by seed 7, 8 and 9 were −2.43, −4.17 and −8.47 points (sample SD 3.11).
The 2,000 paired group resamples gave a central 95% interval of −13.30
to +2.03 points, conditional on these fits. The directional hypothesis
failed. Three seeds cannot establish a general ranking. The schedule
also changes which tasks receive the higher learning rates early on.

* **Retention.** Replay reduced Small's peak-to-final validation drop by
  4.17 points on addition and 10.42 on linear equations relative to
  strict order. Addition changes were 0, −9.38 and −3.12 points. Peak
  addition accuracies were only 9–16% in these two arms. Low peaks
  limit how much forgetting can be measured. Replay still trailed
  shuffling by 1.09 points on the primary metric.
* **Mixed batches.** Heterogeneous Small scored 8.33%. Its +1.00 point
  change from shuffle varied from −1.01 to +2.08. This comparison
  changes minibatch membership.
* **Trace budgets.** Small with complete traces scored 7.74% (+0.41)
  using 92,030 supervised tokens. At 22,400 tokens, masked traces scored
  6.31% (−1.03). Masking the same answer positions without trace labels
  gave 6.13%. The apparent gain did not persist at equal token count.
* **Paired syntax.** Across three evaluations of 200 pairs, syntax
  practice raised both-correct counts from 25 to 43 (+3.00 points,
  paired group interval −0.33 to +8.33). Consistent responses rose from
  241 to 430. Of the latter, 387 agreed on a wrong answer. The shuffled
  model lost 28 correct answers on rewriting and gained 15. The syntax
  model lost six and gained seven. Neither model solved both versions of
  any renamed power, expanded power or external syntax pair.

A control given the task family and always predicting its most frequent
training target scored 5.21% on the primary metric. The same expected
score follows from drawing an answer from that family. Shuffled Small
reused a training-family answer in 485 of 600 parameter trials, including
52 of its 53 successes, and in 243 of 450 target-disjoint trials, with
zero successes there. Reuse is compatible with several mechanisms.

## Where the power rule broke

On the 36 problems at degrees 7–9, each entry below is a count out of 36
using the same problems for each seed. The external column uses its own
36 power problems. Fixed controls have a single count.

| Inputs and computation | Public, seeds 7 / 8 / 9 | External, seeds 7 / 8 / 9 |
| --- | ---: | ---: |
| Every direct decoder arm | 0 / 0 / 0 | 0 / 0 / 0 |
| Supplied parser, separate MLPs | 0 / 0 / 0 | 0 / 0 / 0 |
| Supplied parser, learned arithmetic units | 12 / 36 / 24 | 12 / 36 / 24 |
| Canonical reader, exact arithmetic | 0 / 0 / 2 | 0 / 0 / 0 |
| Canonical reader, learned units | 0 / 0 / 2 | 0 / 0 / 0 |
| Varied reader, learned units | 0 / 0 / 0 | 0 / 0 / 0 |
| Affine readout | 0 | 0 |
| Supplied product feature | 36 | 36 |
| Exact parser and rule | 36 | 36 |
| Symbolic solver | 36 | 36 |

The numerical units trained on independent multiplication and decrement
examples. The largest training product was 192. With correct fields the
learned multiplication unit predicted every degree-test coefficient
exactly. The MLPs got none. Arithmetic-unit joint success was 66.67%
with a **33.33-point seed SD**. The canonical reader recovered all
fields in only two of 108 trials. It read the variable and offset
correctly every time but often assigned the degree digits incorrectly.
On the 40 held-out familiar-degree powers, that reader plus learned
units solved every canonical example, then failed every commuted one.
The varied reader plus units solved both versions on 67 of 120 trials.

**Exploratory mechanism check.** The [saved weights](results/academy_ii/training.json)
show why validation was misleading. The multiplication factors select
`a` and `n` exactly. The additive unit outputs `w₁a + w₂n + w₃b + w₄`.
Its slopes on `n` were 0.824, 0.928 and 0.888. All three round to the
right decrement throughout the smaller validation range. For every integer
coefficient from 110 to 157 with offset 3, seed 7 succeeds only at degree 7,
seed 8 succeeds at 7–9 and seed 9 succeeds at 7–8. The
[finite bounds](results/academy_ii/rounding.json) enclose FP32 dot-product
error under round-to-nearest. Tests exhaust the integer boxes. These bounds
say nothing about convergence of a different fit.

The modular pipelines were given the derivative task, operand roles,
operation types and renderer. They test **execution**. The product
control supplies the crucial multiplication. Only mixed decoders faced
task selection from raw text. No condition established autonomous rule
discovery.

## Failure counts and resources

Across the 51 direct decoder fits, 628 of 29,376 public primary outputs
were exact and mathematically correct. There were 24,311 incorrect
gradable responses, 2,229 invalid, 331 unterminated and 1,877 unsupported.
Only 17 successes were on target-disjoint prompts. There were none on
larger magnitudes, new degrees, compositions, unseen operation families
or external anchors. These are output counts over repeated cases.

For shuffled Small, the six public strata gave 3.07% prompt accuracy,
3.30% equal-group accuracy, 1.19% equal-target accuracy and 1.95% equal-family
accuracy. The symbolic solver passed all 576 public and 108 external
anchors. The [second parser](results/academy_ii/diagnostics.json.gz)
agreed on all 6,446 acceptances across models and views. It declined
63 incorrect responses. No shared, gradable case disagreed. This checks
the bounded grammar and shares the prompt reconstruction code.

One-thread Linux FP32 fitting took 625.95 seconds including fresh worker
startup, validation and reloads. Summed training-loop time was 405.07
seconds. Peak worker RSS was 385.33 MiB. Inference including audits took
108.89 seconds and peaked at 411.43 MiB. Shuffled Small, Nano and Rotary
averaged 8,740, 1,651 and 1,874 supervised tokens/s respectively. Windows
performance remains unmeasured.

[Per-fit counts](results/academy_ii/evaluation/metrics.csv) ·
[paired changes](results/academy_ii/evaluation/comparisons.csv) ·
[family records](results/academy_ii/evaluation/scores.json.gz) ·
[all estimates](results/academy_ii/evaluation/estimates.json.gz) ·
[exposure](results/academy_ii/exposure.json)

## Reproducibility and status

* **Implemented and tested.** The split audits, matched schedules, trace
  masks, role readers, arithmetic controls, checkpoint checks, grading and
  paired analysis run locally. The original prototype also ran for three
  steps. Its smoke results serve only as an integration check.
* **Evaluated.** All 63 trained fits and fixed comparators were scored.
  A [clean-source repeat](results/academy_ii/repeat.json) matched all
  126 tensor digests, all 158 prediction logs, scores and estimates on
  this machine. The [restart states](results/academy_ii/restart_check.json)
  matched after excluding time and throughput. The operational controls
  and finite FP32 bounds support only the stated domains.
* **Open.** Independent replication, general rule selection, stable
  out-of-range field reading and performance on Windows remain unverified.

## Next experiment

Freeze a fresh factorial panel crossing digit role, operand width,
variable name and expression order. Test reader tags before arithmetic.
Train decrement on independently varied offsets and coefficients, and
require raw error margins over withheld ranges. To separate recency
from learning rate, repeat the four orders with a constant rate in
a separately registered design. Keep the released cases for regression.
