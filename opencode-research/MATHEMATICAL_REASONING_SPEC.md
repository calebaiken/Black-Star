# Mathematical Reasoning Specification (preregistered)

Branch: `research/opencode-compositional-intelligence` (baseline `main` `f0c64ca`).
Protocol id: `opencode-compositional-intelligence-v1`.
This document was written before the locked confirm run. Changes after the confirm run are
recorded as post-hoc and must not be presented as preregistered.

## 1. What is being built, and what is not claimed

The branch contributes four separable mechanisms and one shared evaluation harness:

1. **MIR — guard-aware mathematical intermediate representation** (`blackstar/mir/`):
   immutable hash-consed DAG, canonical AC flattening/sorting, explicit non-total
   constructs (division, exponentiation, `log`, `sqrt`, `exp`, trig) with recorded domain
   guards, plus a guard-aware equivalence engine that returns
   `valid` / `conditional` / `refuted` / `unknown`.
2. **Deterministic skill primitives and an independent replay verifier**
   (`blackstar/skills/rules.py`, `verify.py`): ten supplied deterministic transducers and a
   verifier that re-parses a certificate in a fresh MIR store and re-checks every step.
3. **Consolidation** (`macro.py`, `engine.py`): candidate composite skills are mined as
   contiguous subsequences of verified training derivations, validated by replay on their
   observed source occurrences, and admitted to the library only after passing a
   development-split retention gate.
4. **Learned selection and explicit memory** (`policy.py`, `memory.py`): a compact
   PyTorch ranker selects among supplied actions using features that exclude task ids and
   concrete answer text; a nearest-structure memory proposes verified rule sequences as
   plans that are executed and verified inside the same budget.

**Capability classification.** Everything a deterministic rule, MIR equivalence check,
SymPy differentiation, or verifier does is *supplied* capability. Macro mining is
*discovered composition* over supplied primitives, validated by replay and dev benefit.
Policy scores and memory retrieval are *learned/statistical selection*; they never execute
model-emitted expressions and contribute no mathematical facts of their own. No result in
this branch is attributed to an external LLM or vector database.

## 2. MIR

### 2.1 Nodes and store

- Hash-consed immutable nodes (`Store`): structurally identical expressions share one id;
  ids are store-local and never used as features or labels.
- Operators: `num` (exact rational), `var`, `add`, `mul`, `neg`, `div`, `pow`, `sqrt`,
  `log`, `exp`, `sin`, `cos`.
- `add` and `mul` are flattened and canonically sorted (AC canonical form); numeric
  negation is folded (`-2*x` and `(-2)*x` share a node; double negation folds), and
  integer exponents accept signed values. `Store.neg`, arithmetic normalization and
  canonical rendering are deterministic.
- Parser: bounded recursive-descent, no `eval`/`exec`, `MAX_SOURCE = 1024`; malformed
  input or forbidden characters raise `MIRError`. Numeric literals are parsed as exact
  rationals (no floats in the representation).

### 2.2 Guards and assumptions

- A **guard** is a predicate that must hold for a rewrite to be total: division requires a
  nonzero denominator, negative/even powers require nonzero base (as implemented),
  `log`/`sqrt` carry their domain conditions.
- `Assumptions` records per-variable sign/nonzero/integer conditions and a finite set of
  syntactically canonical excluded expressions (`!= 0`). Contradictory sign assignments
  raise `MIRError`.
- `required_guards(store, node)` returns the guards needed for the expression to be total.
- `guard_implied(store, guard, assumptions)` decides implication using: sign/nonzero
  classes of single variables, propagation through canonical products/powers/quotients,
  and exact SymPy factorization of the guard expression against excluded factors.
- `undischarged_guards(store, node, assumptions)` reports guards not implied by the current
  assumptions. `guard_implied` is deliberately incomplete: unknown is never treated as
  implied.

### 2.3 Equivalence statuses

`equivalence(store, lhs, rhs, assumptions)` returns an `EquivalenceReport` with:

- `valid`: both sides defined everywhere on the assumed domain and equal there (all
  domain obligations discharged);
- `conditional`: equal wherever both sides are defined, but the problem assumptions do not
  discharge some guard; `report.obligations` lists them;
- `refuted`: an explicit rational counterexample witness is found where both sides are
  defined and differ (or a domain violation refutes totality);
- `unknown`: none of the sound procedures decides it.

Proof procedures (sound, incomplete): canonical AC identity; exact guarded rewrite
normalization; exact SymPy identity check as a separate confirmation channel; and a
bounded rational witness search for refutation. `simplify`/`trigsimp` are gated behind
`count_ops <= 70`; direct proof is not duplicated; defensive counterexample grids are
capped. `sympy_naive_equivalence` is retained only as the *unsound baseline* (it calls
SymPy simplification without domain accounting) and is never used to accept a step.

### 2.4 Frozen 69-case domain corpus (`blackstar/mir/corpus.py`)

Labels follow total-on-domain semantics. Expected counts: 31 `valid`, 20 `conditional`,
18 `refuted` across categories: polynomial identities (valid and refuted), rational
identities (conditional on excluded zeros), square-root/absolute-value domain traps,
log/exp domain restrictions, and assumption-conditioned variants. The corpus is frozen;
it is a diagnostic benchmark (not a train/test split) and all 69 cases are reported.

### 2.5 Independent replay verifier (`blackstar/skills/verify.py`)

`verify_trace(source, target, steps, assumptions)` re-parses every `before`/`after` string
into a fresh MIR store and checks each step:

- `PURE_RULES` (`arith`, `collect_terms`, `expand`, `factor_common`, `diff_squares`,
  `add_fractions`, `cancel_common`, `cancel_product`): MIR equivalence must be `valid`
  under the accumulated assumptions after adding the step's guards.
- `differentiate`: SymPy recomputes the derivative of `before` with respect to the declared
  variable and must match `after` exactly (zero difference via exact/cancel/expand/simplify);
  guards on both sides are accounted for.
- `substitute`: structural substitution of the named target by the declared replacement,
  re-parsed independently.
- The final expression must be equivalent to `target` under the accumulated assumptions,
  and `total` is true only if no residual undischarged guards remain.
  `residual_guards` are reported rather than hidden.

## 3. Deterministic skill primitives (`rules.py`)

Ten supplied global deterministic transducers; canonical preorder, first applicable site
unless naturally global: `arith`, `collect_terms`, `expand`, `factor_common`,
`diff_squares`, `add_fractions`, `cancel_common`, `cancel_product`, `differentiate`,
`substitute`. Rules that cancel or divide return the nonzero guards they rely on
(e.g. `cancel_common` on `x*y/x -> y` emits guard `x`). These rules encode deterministic
symbolic procedures; they are fixed inputs to search, not learned policies.

## 4. Bounded search and certification

- `Engine.solve(task, method, policy=None, plans=())` searches over actions produced by the
  primitives (and macros when enabled). Methods: `dfs_catalog`, `dfs_size`,
  `dfs_learned` (uses a supplied compact policy), `best_first_h`, `beam_h`
  (`beam_width = 3`), `random_valid`.
- Budget (`Budget`): `max_states = 60`, `max_verifications = 300`, `max_depth = 8`,
  `max_prim_steps = 24` for confirm; ladder probes at `(15, 75)` and `(30, 150)`.
- The **goal test is exact canonical sexp equality** to the task target. Semantic
  equivalence is never used as the search goal (otherwise identity tasks would "solve"
  with zero steps).
- Each candidate transition is checked by the per-step verifier before acceptance; an
  accepted solution is then independently replayed from source strings by `verify_trace`.
  Every reported solved row increments `verifications`; the replay call is counted.
- Failure reasons are explicit: `state_budget`, `verification_budget`, `depth_budget`,
  `frontier_exhausted`, `conditional_only`, etc.
- **Explicit plans** (from memory) are executed before normal search and consume the same
  `states_expanded`, `verifications` and `prim_steps` budgets; every planned step must
  verify. `plans_tried`, `plan_steps` and `solved_by_plan` are recorded.

## 5. Macro consolidation

- Teacher rollouts (`best_first_h`, primitives only) run on the train split; each solved
  task immediately yields a `TraceExample` via `Engine.build_trace` (traces are captured
  right after each solve, never after a later solve).
- `mine_macros` considers contiguous rule subsequences of length 2–4 occurring in
  `min_tasks >= 3` traces across `min_groups >= 1` task shapes (config); at most 24
  candidates.
- Every candidate is validated by replaying its rule sequence on each observed source
  occurrence from a fresh MIR store (`validation_ok`); invalid candidates are discarded.
- **Dev retention gate** (`retain_macros`): backward elimination starting from all
  validated candidates. At each step evaluate every single-macro removal on dev with
  `best_first_h`; drop the removal leaving the best lexicographic objective
  `(solved, -mean_verifications, -mean_states, -mean_prim_steps)` (ties by alphabetical
  macro name) if that objective is at least as good as the current library's; otherwise
  stop. Trial evaluations are cached by the active macro set. Evaluation on test/physics
  uses the frozen retained library, including its exact strings in the results. An
  invalid-order shuffled control (`s_<name>`, rule sequence reversed or rotated if
  palindromic) is evaluated on `best_first_h` to isolate composition order/validity from
  added branching.

## 6. Learned selection

- Compact PyTorch ranker (`RankNet`, hidden 24, 1,992 parameters for 12-op bag + rule
  one-hot etc.) trained on action-ranking decisions extracted from verified train traces
  only; dev traces select the best epoch; weights saved under ignored `runs/opencode/`.
- Features (`action_features`) depend on the current expression, candidate action and goal
  expression; they never use task ids, shape names, or concrete answer strings.
- Reported as a learned selector over *supplied* actions; compared against all
  deterministic methods at matched budgets. Prior evidence suggests learned selection may
  tie or lose; either outcome is retained.

## 7. Explicit memory

- `StructuralMemory` stores, per verified training trace: an operator-share histogram over
  the source expression (coefficients, variable names/ids excluded), root operator,
  variable count, and the verified primitive rule sequence. Task id is stored only to
  exclude a task's own record from retrieval.
- Retrieval: cosine similarity plus a root-op bonus and variable-count proximity; top-k
  (`k = 4`) unique rule sequences become explicit plans verified by the engine.
- Controls: `empty` (no plans), `shuffled` (rule sequences permuted across signatures,
  seed 0), and train-only provenance (memory built only from train traces, panel tasks
  exclude any source already present in the frozen dataset). Panel tasks are fresh
  instances of train shapes generated with a separate seed; test split is also reported.
- Metrics: solved rate, verifications, states, plans tried, plan success; paired bootstrap
  95% CIs on structural minus control.

## 8. Adaptive reasoning / STOP gate

- Budget ladder `(2,12) -> (15,75) -> (60,300)` evaluated with and without macros on the
  eval splits (test + physics). The low rung `(2,12)` was chosen before confirm from the
  pilot ladder sweep so that both train and eval splits contain low-budget failures and
  successes; high budget is `(60,300)`.
- A compact logistic STOP gate predicts whether a low-budget failure would succeed at the
  high budget. It is trained only on train-split tasks whose low-budget attempt failed
  (label = whether the high-budget attempt succeeds), with features: structural signature,
  root op, variable count, low-budget state/verification fractions and failure reason,
  macro mode indicator. Per-mode low-failure counts and positive rates are reported; if
  the training label is constant (no negative train examples), the gate is degenerate and
  this is reported as a negative result rather than hidden. It is evaluated on the eval
  splits against fixed-low and always-continue (verification-guided) strategies, with
  confusion counts over low-budget failures reported.
- Note: the verification-guided strategy's accepted answers are always verified, so
  accepted accuracy is 100% by construction; coverage/cost, not accepted accuracy, is the
  discriminating metric.

## 9. Physics transfer and identifiability

- Physics split shapes (11): potential derivatives `harmonic`, `coupled`, `pendulum`,
  `quartic`, `central_gravity`, `driven`, `double_well` (intended `differentiate, arith`)
  and conservation identities `ho_conserve`, `quartic_conserve`, `pendulum_conserve`,
  `double_well_conserve` (intended substitution + cancel/expand/collect sequences).
- Skills and macros are learned from the algebra train split only (no physics traces),
  frozen, and reused on physics. Comparisons: all base search methods with and without the
  frozen algebra-derived macro library, plus `best_first_h+shuffled_macros` (invalid-order
  control), versus primitives-only from-scratch; shuffled memory control is evaluated
  separately.
- Signed coefficients and identifiability are evaluated in a separate block
  (`identifiability`) from transfer: static MIR probes check sign flip `k*x**2` vs
  `-(k*x**2)` refuted, equivalent prefactors `(c/2)*(2*k)*x` vs `c*k*x` valid, coefficient
  doubling and half-prefactor changes refuted, degenerate mass `m*v*(-(k*x)/m) = -(k*x)*v`
  conditional without `m != 0` and valid with `m` excluded, and `k*x/m` vs `0` refuted.
  For every solved physics task with a nonzero exact target, the negated target and a
  doubled target must be refuted as identities, and a proof with the negated conclusion
  must be rejected. Domain traps (`sqrt(x**2)=x` refuted unconditioned, valid under
  `x >= 0` and under `x > 0`; `x/x=1` conditional) and residual-guard derivations remain
  in the adversarial block. We do not claim a full physical-law identification result;
  these checks test guard-aware sign/scaling sensitivity and degenerate limits.

## 10. Falsifiable hypotheses (H1–H5)

- **H1 (MIR):** On the 69-case corpus, MIR returns 69/69 expected statuses with zero
  unsound `valid` claims; naive SymPy marks at least one conditional/refuted case valid
  (measured 17/41 unsound); SENTINEL v3 projection decides a correct subset only
  (54/69) and leaves the rest undecided. MIR DAG node counts stay below logical tree sizes
  under repeated sharing. Falsified if MIR produces any unsound `valid`/`conditional` or
  misses expected statuses.
- **H2 (Consolidation):** Retained macros reduce mean verifications/states or increase
  solved count on unseen test shapes at matched budgets vs the same method without macros;
  certificates remain verified (no false accepts in adversarial corruption checks).
- **H3 (Learned selection):** `dfs_learned` beats deterministic controls on held-out
  structures. Falsified if it ties or loses; a tie/negative is reported as such.
- **H4 (Memory):** Structural memory beats empty and shuffled controls on fresh panel
  instances beyond the learned policy, with low leakage; negative transfer is reported.
- **H5 (Physics transfer):** Frozen algebra-derived macros reduce verifications or improve
  solved count on physics vs from-scratch and invalid-order shuffled-macro controls.
  Falsified otherwise. Signed-coefficient/identifiability checks are reported separately
  and do not by themselves establish transfer.

## 11. Acceptance and reporting rules

- Freeze `opencode-research/configs/opencode_confirm.json` and `opencode-research/results/frozen_tasks_confirm.json`
  (SHA-256 recorded) before the single locked confirm run; evaluation code is committed
  before scoring. Pilot runs are exploratory and separate.
- Report all conditions, budgets, seeds, n, paired bootstrap 95% CIs (2,000 resamples) for
  primary contrasts, failure reason counts, resource peaks, and negative findings.
- No tuning on the locked test split. If a bug is found after the confirm run, it is
  reported, fixed, and both runs are disclosed; the first result is retained.
- Deterministic solver performance is never attributed to learned intelligence.


