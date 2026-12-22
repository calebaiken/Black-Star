# Autonomous structure and scientific identification · prospective protocol

Parent `research/jepa-auxiliary` at `d01a37864dbb06544a4bf2aa1a34216db16a0263`.
Black Star 0.5.0. This is a sequence of prospective registrations. A track must
have its own dated-in-Git design, executable scorer, dataset commitments and
fit grid **before** its pilot. Later tracks may use engineering experience from
earlier ones. They must use new groups for new claims. PRs #1–7 remain public
regression fixtures. JEPA stays off by default.

## Common contract

1. Generate all stages in one deterministic pass. Publish the configuration
   and canonical SHA-256 digests of the development, bank, inference and
   separate reference records. Keep the large regenerable files local.
   The smoke cells test paths only. No decisions use smoke scores. Validation
   monitors training. Use the final fixed step even if validation peaks early.
2. Use a separate pilot and five fresh confirmation seeds, with paired data,
   row orders and optimization schedules within contrasts except where the
   intervention explicitly changes them. Order fits by a fixed seed-dependent
   shuffle. Record initial tensors, all updates, counts of scalar or token
   labels, RNG, optimizer and checkpoint hashes. Exercise interrupted
   training at 57% of steps for each first-seed condition.
3. Seal **all** weights and training summaries for a stage before releasing
   inference inputs. Commit the seal before first scientific inference.
   Inference receives model inputs and allowed development information only.
   Give the grader the reference file after publishing every raw prediction
   hash. Keep every first result. Pilot effects cannot select seeds or remove
   controls. Freeze the exact confirmation schedule in a separate commit
   referencing the pilot. Scope changes require new prospective records.
4. Compute condition differences within each seed and physical/structural
   group. Average dependent views first, then groups, then seeds. Reuse a
   fixed deterministic comparator across seeds. Show individual seeds,
   mean paired differences (named arm minus reference), seed SD and central
   95% percentile intervals from 4,000 crossed resamples of paired seeds and
   whole groups. Retain declared strata. Intervals describe sensitivity
   within the generator and chosen seeds. Small panels, shared generators
   and multiple comparisons limit population inference. Require a favorable
   interval excluding zero for directional support on a named endpoint.
   A direction on one metric cannot establish a broad benefit.
5. Use single-threaded CPU PyTorch, AdamW (default betas, weight decay 0.01),
   fixed rates, one batch per update and global norm clipping at 1 unless
   overridden. Check disk space before training and between fits (at least
   2 GiB free), peak process memory during training and between jobs
   (target under 2 GiB, stop at 3 GiB). Keep large arrays, logs,
   predictions and checkpoints in new ignored directories. Record process
   CPU times and high-water marks. Timing is descriptive. Repeat the
   experiments in a fresh installation and compare value digests separately
   from file bytes, elapsed time and independently derived controls.

## A–B · Programs for differentiation

**Question.** In a parsed polynomial, does learning which operations and
operands matter locally transfer to a never-trained combination of a product
and a nontrivial chain? Can a small number of distinct joint examples
replace a supplied location?

* Work in one real variable with a finite AXIOM grammar. Derivatives of
  constants and variables, arithmetic, and a fixed rule library are
  supplied to the modular systems. Learned outputs are decisions about
  where and how to use those rules. Direct answer generation gets text only.
  Use an explicitly restricted nonzero real domain for division by the
  independent variable. Report unsupported syntax separately.
* Reserve **all** products having two variable-dependent factors and at
  least one immediate power of a non-leaf variable-dependent base. Admit
  regular products and such powers separately in strict training.
  Include held-out individual operations in new structures as a control,
  multiple competing same-type nodes, a harder nested composition and a
  rational stress panel. Vary literals, association, order and variable.
  Test renamings and commutations as paired views only. Block anonymized
  associative/commutative tree keys and canonical input and derivative
  coefficient maps across splits. Exclude released polynomial groups.
* Keep the PR #6 recurrent tree encoder. Adapt its pooled route readout
  to multiple candidates. Compare a per-node supervised pointer, graph
  attention, iterative refinement and deterministic selection. Include
  supplied location and rule interventions. Supervise operator selection,
  operand edges and local rule choice on development only. Require the
  executable program to use the actual predictions. Report exact address
  sets, binding, rules and joint recognition, errors passed on to the
  derivative, response status, independent equivalence and SENTINEL
  verification. Score the full denominator including missing outputs.
* Primary zero-shot comparisons on the new product-chain panel are
  supervised pointer versus global, attention versus pointer, and iterative
  versus pointer on whole-program recognition and jointly verified
  derivative fraction (higher). Secondary diagnostic comparisons use
  gold locations, gold bindings or gold rules one at a time, and exact
  structure. Compare a Black Star Small answer-only decoder on verified
  success. There is no oracle rescue in a learned score.
* Train the pointer with 0, 1, 2, 5 and 10 distinct joint examples
  replacing regular examples at identical positions. Match the number of
  presentations per replaced example. The primary dose contrast is
  10 minus 0 on the same two endpoints. Preserve the entire curve,
  including nonmonotonicity. Call these distinct examples and disclose
  repeat counts. Keep novel test trees disjoint even at the highest dose.
* Order study is development only. Trigger only if the zero-dose pointer
  exceeds 10% whole-program accuracy on the pilot validation set averaged
  over pilot seeds. Compare shuffled interleaving, strict increasing
  complexity and replay by permuting the same complete batches, followed
  by a shared mixed practice block. Record validation performance just
  before and after practice by difficulty. No test-based schedule choices.
* A separate design record will fix numerical bounds, banks, seeds,
  objective weights, contrast table and endpoint definitions before fitting.
