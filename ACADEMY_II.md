# Academy II · controlled mathematical generalization

This protocol fixes the comparisons before the 300-update fits. It extends
[the original curriculum](EXPERIMENTS.md), [Dynamics](RESEARCH.md) and the
[derivative-only study](GENERALIZATION.md). It is separate from the
39-family `academy_v2` catalogue. The baseline is `b642be8` on
`v0.5-mathematical-transfer`, including Verification. The original ten
[result hashes](results/academy_ii/history.json) refer to `25f5976`.

See the [reported results](ACADEMY_II_REPORT.md) and
[PowerShell guide](ACADEMY_II_REPRODUCTION.md). The hypothesis section
below is the original preregistration from `296b606`. The supplementary
checks and retrospective analyses are separately identified.

## Questions and fixed endpoints

1. Does ordering **the same homogeneous batches** from addition to linear
   equations to powers improve transfer? The primary contrast is Small
   strict minus Small shuffled, on the unweighted mean of three family
   accuracies in `parameter`. Use exact polynomial equivalence at the last
   update. A nonpositive average fails to support this directional hypothesis.
2. Does replay reduce addition forgetting relative to strict order? Measure
   maximum minus final validation exact accuracy at 25-step intervals.
   Also record validation loss increase from its minimum, the linear-task
   analogue, all curves and reverse order. No accuracy loss from a zero peak
   is a floor effect. Compare the two Nano models separately.
3. Does practicing varied syntax improve the fraction correct on both
   texts of a held-out pair? Compare `small_syntax_mix` to Small shuffled
   on `syntax`, then check residual failures on unseen variable names,
   expansions and external syntax. Identical wrong outputs can be consistent.
4. Can separately taught multiplication and decrement units execute new
   derivatives? Compare against a generic MLP, first with a supplied parser,
   then with learned tags. The primary component endpoint is joint derivative
   correctness on degrees 7–9. Inspect product, decrement, extraction and
   reconstruction separately. A supplied product is a positive control.
5. Does trace supervision improve the Small primary endpoint at a fixed
   update budget, and does the same direction persist at fixed supervised
   tokens? Equal counts cannot equalize information content.

All other breakdowns are diagnostic. Keep all three predeclared paired
seeds 7, 8, 9 irrespective of scores. There is no hyperparameter search or
best-checkpoint scoring. Tests, smoke and development validation are the only
inputs to implementation checks before freezing. Never use final results for
model selection. Any subsequent change requires a separately labeled study.

## Identity, data and blinding

[Data freeze](results/academy_ii/dataset.json) and [external commitment](results/academy_ii/blind_commitment.json)
were made at `57741c3`. The public sampler uses local RNGs derived from
23018 for the catalogue and 23019 for additional tests. The mathematical
ID uses the first 96 bits of SHA-256 over a version, operation and normalized
key. Compare full keys as well. Use sorted operands for commutative arithmetic,
the normalized (a,b,c) for ax+b=c and the **canonical derivative** for all
differentiation. A changed constant, commutation, expansion or permitted
renaming cannot put that derivative into another primary split. References
use the variable in the problem. A renamed answer must follow it.

[Construction](blackstar/academy_ii/data.py) uses integer arithmetic.
[The second check](blackstar/academy_ii/problems.py) reconstructs a typed
polynomial over the rationals with the bounded Black Star parser. It solves
linear equations by exact substitution and checks generated calculus answers
with symbolic differentiation or polynomial integration. No generated
Python runs. The [audit](blackstar/academy_ii/audit.py) recomputes identities
and checks full labels, duplicate inputs, group ownership, reserved powers,
target intersections and paired anchors. [Exposure](results/academy_ii/exposure.json)
uses training indices only.

| Stratum | Addition | Linear | Power | Other | Purpose |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 160 | 160 | 160 | 0 | 480 prompts, 400 groups, 120 targets |
| Validation | 32 | 32 | 20 | 0 | Curve and checkpoint diagnostics |
| Parameter | 64 | 96 | 40 | 0 | Familiar component values in new pairs |
| Target | 35 | 35 | 80 | 0 | 54 distinct unseen answers, 110 groups |
| Magnitude | 32 | 32 | 30 | 0 | Larger addends, roots or coefficients |
| Degree | 0 | 0 | 36 | 0 | 12 familiar coefficients per new exponent |
| Composition | 0 | 0 | 0 | 32 | Extra linear term or shifted square |
| Family | 0 | 0 | 0 | 64 | 32 multiplications and 32 C=0 integrals |
| Blind | 36 | 36 | 36 | 0 | Separately drawn, externally held sample |

The six public test strata contain 576 primary prompts. Addition uses
distinct pairs in 0–39, reserving sums divisible by five. Linear equations
use a,b in 1–10, eight even roots 70–84 and whole held-out coefficient pairs.
Odd roots 71–83 test unseen answers on familiar pairs. All 160 scalar
parameter examples have a training target. Holding out (a,n) for a power
necessarily holds out the derivative as well. Training coefficients rotate
over 40 integers from 110–157 excluding residue 5 modulo 6. There are two
training offsets per derivative (0 and 3). The eight omitted coefficients
supply a separate target-disjoint test. Training degrees are 2–6.
No training row contains a derivative of degree 7–9 as its input problem.

Score **416 public paired views separately** on the 200 parameter anchors.
Commute addition or multiplication, or reverse an equation (200). Rename
x to y (136), change the constant (40), or factor off one x (40). Each
transformation pairs with its own original. No view contributes an extra
primary sample. Some mathematical families resemble earlier work. All
weights are newly initialized, with no historical fit, score or example
retrieval at inference.

A [standard-library authoring program](examples/academy_ii_blind.py) uses
a fresh 128-bit key, no training imports and separate label calculations.
Run it in a sibling directory in an isolated interpreter. Only hashes and
count enter Git. It reserves sums 60–68, roots 85–96, and a separate
coefficient pool for degrees 7–9. There are 108 anchors, plus 108 syntax
changes and 72 renamings to z. Scripts, models and data ranges are known.
The random instances are withheld. This is procedural blinding within one
project, with no external human adjudicator. A dummy-key development check
caught the original draft's overlapping sums 70 and 71 before the freeze.
Never put the seed, questions, individual predictions or labels into Git.
Lock evaluation code and the last checkpoint hashes before opening the sample.
Validate all rows and the commitment in a separate process before scoring.
Keep blind raw predictions outside the checkout.

## Ordering and resources

[CPU configuration](configs/academy_ii.json) and [compressed banks](results/academy_ii/batches.json.gz)
were frozen at `8fe7436`. The [budget commitment](results/academy_ii/budget.json)
covers ordered training IDs, actual batch indices and settings. Each seed
controls model initialization directly. Named independent streams generate
per-family permutations, the shuffle, replay, heterogeneous mixing and masks.
The [ordering adapter](blackstar/academy_ii/schedule.py) first generates ten
complete visits per family, then permutes 300 batches of 16. Sort stably
by stage or interleave the same family subsequences. The within-family
order and the multiset of whole minibatches are identical across order arms.

| Order | Allocation in updates |
| --- | --- |
| Shuffle | Permute all 300 homogeneous batches |
| Strict | 100 addition, 100 linear, 100 power |
| Replay | 75 addition, then 15 addition and 85 linear, then 10 addition, 15 linear and 100 power. Shuffle family labels inside each stage. |
| Reverse | 100 power, 100 linear, 100 addition |

Every decoder receives 4,800 examples on one CPU thread, FP32, AdamW
at .001 with cosine decay to .0001 and norm clipping at 1. Compute mean
cross-entropy over supervised tokens within each prompt and average over
the batch. No accumulation, early stopping, sampling at decode time or
verifier feedback. Generate from BOS, prompt, SEP only. Stop at EOS within
24 tokens, including the stop. The longest public prefix is 23 tokens.
The answer and its length are unavailable to decoding. The registered
architectures cross all four orders, with identical initial tensors within
each architecture and seed.

| Decoder | Architecture | Context | Parameters |
| --- | --- | ---: | ---: |
| Small | 64 wide, 2 blocks, 4 heads, learned positions | 64 | 122,240 |
| Nano | Original 144 wide, 4 blocks, 4 heads | 48 | 1,049,472 |
| Rotary | 144 wide, 4 rotary blocks, RMSNorm, gated FFN | 128 | 1,038,674 |

The shared decoding limit fits all three contexts. Architecture contrasts
change width, depth or other design choices together. The comparison cannot
attribute an effect specifically to rotation. These models receive answer
tokens during teacher forcing only. They do not receive extracted operands,
correct arithmetic features, or symbolic help at test time.

### Separate Small interventions

Use shuffled order and matched initialization. The standard budget is
22,400 answer and EOS tokens per seed. The heterogeneous arm interleaves
individual examples, keeping multiplicities and changing batch membership.
The syntax arm replaces every second visit with a length-preserving
rewrite. It keeps answer tokens, group exposure and logical batch order.

Full traces append a checked arithmetic identity or two intermediate
operations **after** the answer EOS, then a second EOS. This keeps greedy
answer evaluation uniform and prevents future trace tokens conditioning
the answer. Fixed-update traces supervise 92,030 tokens. Token-matched
traces keep a random ceiling-half of each original answer's labels and
fill the remaining budget with trace labels (12,800 answer and 9,600
trace labels). A mask-only control keeps the same 12,800 answer positions.
All variants see the same unmasked teacher-forced answer inputs. Trace
compute, context lengths and information differ.

### Components and controls

Two [bidirectional readers](blackstar/academy_ii/components.py) predict
five roles per input token. One sees canonical training powers. One cycles
through six renderings, three orders times x and t. Each sees every power
prompt 30 times under matched permutations. Fixed code copies spans,
parses digits and renders the result. No derivative label is used to train
the reader. Missing fields lead to abstention.

Two separate synthetic operation streams use seed 23020, no derivative
data, and fixed input roles [u,v,z,1]. For each head train on ±1–32,
v=2–6, and independent offset z from −3, 0, 3. One learns uv and the other
v−1 with distinct permutations and disjoint parameters. The largest
training product is 192, below the smallest derivative coefficient of 220.
Use magnitudes 33–40 for validation. Predict both outputs on [a,n,b,1].
Report raw error and rounded integer results. One system uses the existing
multiplication and accumulation units with projection and a late sparsity
penalty. The other has separate one-hidden-layer SiLU MLPs. Each uses
300 shared optimizer steps with 16 examples per head. Loss is scaled by
192 and 5 before mean squaring. Optimizer clipping is shared. Different
learning rates and supervision make these diagnostic controls.

Cross the exact parser and both readers with exact arithmetic and each
learned operator pair. Also compare fitted linear readouts with and without
a supplied product, and a symbolic solver over all tasks. Exact parsing uses
a single normalized nonconstant monomial. Monomial-only pipelines receive
a derivative request and are scored only on derivative families, including
the unsupported compositions. Controls supply the operation selection,
variable copying, output slots, rounding and grammar. They measure execution
of a prescribed rule. They cannot show discovery or autonomous rule selection.
Only joint decoders face task selection from mixed problem text. Even correct
outputs alone cannot establish discovery.

## Scoring and uncertainty

Count text matches and exact equivalence using the independent bounded
rational answer grader. Separate wrong values, invalid syntax or bytes,
missing EOS, unsupported expressions and abstentions. None count as successes.
Report prompt rates, mean within-group success, all-prompts-correct groups,
and equal-family means. For pairs report the correctness of each side,
both correct, lost and gained answers and consistency of two gradable
normalized responses. Include invalid pairs in the unconditional denominator.
Conditioning on two valid responses is a separate diagnostic.

Report complete seed vectors, means, sample SDs and paired changes. Estimate
group sensitivity with 2,000 paired bootstrap resamples using seed 23021,
averaging seeds before resampling. Within families resample scalar targets
or full derivative groups. For linear parameter interpolation resample
the held-out coefficient pairs and the eight reused roots as crossed
dimensions. Reuse the indices across methods. Keep seed variability
separate from the conditional 2.5th and 97.5th percentiles. These descriptive
intervals do not measure all sources of uncertainty. Three paired fits
are insufficient to infer a general ranking.

## Prototype integration audit

The submitted ZIP has SHA-256
`42d61f218fc8fe913ef01e1e0fa1634c9fc86c4b0588e5d9e4877298d019cd2d`.
The four standalone tests and [three-update runner](results/academy_ii/prototype_smoke.json)
ran outside the checkout. Both reloaded 122,240-parameter Small models.
The smoke outputs scored zero. Its raw audit accepted an altered answer,
a forged family and group, an unknown split, and a familiar degree
mislabeled as extrapolation. It removed overlapping answers across
families, leaving a single validation root. It built all test labels in the
training process, coupled shuffle and batch RNG, collapsed error categories
and stored inference-only checkpoints. The new adapter preserves the
homogeneous-batch idea, uses Black Star's restartable optimizer and existing
tokenizer, and validates canonical identities and independent sampler data.
The [integrated smoke](results/academy_ii/smoke.json) checked three updates
and both checkpoint reloads before the sweep.

## Analysis implementation and evidence

[Grading](blackstar/academy_ii/metrics.py) and
[paired analysis](blackstar/academy_ii/analysis.py) were committed at
`baab84e` and `a8ee7f5` before opening the external archive. The pipeline
uses the following order.

1. Regenerate the training tasks and validate every run's settings, sample
   counts, optimizer history, validation metrics, initial tensors and
   checkpoint digests. Fit both derivative readouts using training data.
   Freeze the [training lock](blackstar/academy_ii/lock.py).
2. Validate both catalogue commitments and the full leakage audit. Run
   [inference](blackstar/academy_ii/evaluate.py) using last checkpoints.
   Record answers for each sample separately. Execute the symbolic solver,
   exact parser plus exact arithmetic, affine and product controls as fixed
   comparators. The files for the 25 fitted pipelines have one copy per
   seed. This gives 79 logs per sample including four fixed controls.
3. [Grade](blackstar/academy_ii/report.py) only after saving output hashes.
   Public summaries pool six primary strata. External summaries use the 108
   external anchors. Report each paired intervention separately. Scalar
   answers must be constant rational expressions. Polynomial answers use
   the problem variable and must be defined over the reals. For powers,
   separately count correct input fields, gradeable monomial coefficients
   and exponents. Measure raw arithmetic error only when a numerical
   prediction exists. All joint rates retain missing predictions.
4. Use the same cluster frequency draw across applicable methods within
   each split and family. For crossed linear data multiply independently
   drawn row and column counts. Normalize over all prompts in the draw.
   Take equal family means for primary strata and original family-size
   weights for paired views. Paired differences always subtract the second
   method from the first. The forgetting endpoints use observed development
   curves, with variability across fits only. A positive difference in
   forgetting means more loss of skill. No inference uses a validation
   curve to choose a checkpoint or architecture.

The outputs distinguish exact generated strings, normalized mathematical
answers, training metadata and hashes of restart files. Exact same-code
repetition is a separate check from generalization to another sample.

## Additional diagnostic checks

After the lock and the start of inference, before inspecting scores, two
secondary checks were added. Neither changes a prediction, endpoint or
selection rule.

* For every gradable response try the second, bounded SymPy polynomial
  parser on the response and compare it to the derivative, integral,
  solution or value reconstructed directly from the prompt. Count
  disagreements and narrower-grammar refusals separately.
* Compare decoder accuracy to predicting each task family's most frequent
  training target and to the expected accuracy of drawing a target from
  its training distribution. Give these controls the task family.
  Break ties by the canonical target tuple. For unseen families abstain.
  Count how often a decoder emits a training-family target, including when
  the correct target was held out. Output reuse alone cannot distinguish
  recall from a correct computation.

The two comparisons are descriptive diagnostics. No additional models
are fitted or selected.
