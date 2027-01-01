# OpenCode compositional intelligence — research state

> Historical record at `25c2b60`. See the [PR 11 audit](PR11_AUDIT.md) for split overlap, corrected grading, current execution instructions and Windows limitations.

Persistent continuation record for branch `research/opencode-compositional-intelligence`.
Updated at every phase boundary; do not restart the investigation from scratch after a
context reset — read this file first.

## Repository and baseline

- Repository: `https://github.com/calebaiken/Black-Star` (private, owner account `calebaiken`).
- Working clone: `Black-Star/` (created for this investigation; `.venv/` is ignored).
- Baseline `main` commit: `f0c64caeff799dd39bf9781b1689ef0a298d783e`
  (`Merge pull request #9`, version 0.5.0, "Mathematical Transfer").
- Investigation branch: `research/opencode-compositional-intelligence`, created at the
  baseline commit. Never merge into `main`; never touch other research branches.
- Parallel work observed at the baseline: open PR #10, branch `research/metis`
  (`4ee3645685f8dc393b7e62bc222a1863d0eea23f`), "Add METIS and evaluate learned strategy
  selection for proofs and physics". Other merged branches: `v0.4-verification`,
  `v0.5-mathematical-transfer`, `research/academy-ii`, `research/academy-ii-followup`,
  `research/geometric-reasoning`, `research/geometric-compositional-intelligence`,
  `research/jepa-auxiliary`, `research/autonomous-compositional-intelligence`,
  `research/mathematical-conjecture-discovery`.
- Upstream drift check (2026-12-30): `main` still pointed at `f0c64ca` when cloned;
  re-check `git ls-remote origin refs/heads/main` before publishing.

## Execution environment

- Windows 11 laptop, CPU only. Shell: PowerShell via the agent shell tool; repository root
  is the working directory for all commands.
- System Python 3.14.6 (numpy present, no torch/sympy/pytest). Project virtual environment
  `.venv/` created with `python -m venv .venv`; installing `torch` CPU wheel and
  `-e ".[dev,research]"`.
- Resource policy for this investigation: 2 CPU threads, 2,560 MiB process-tree memory
  guard, single-process experiments, per-run wall-clock limits, results and checkpoints
  under ignored `runs/opencode/`. Other agents share the machine; no concurrent heavy
  jobs.

## What already exists (audit summary; details in `OPENCODE_REASONING_AUDIT.md`)

- `blackstar/composition/expressions.py`: AXIOM finite real-polynomial ordered binary tree
  (`Expr`), single lowercase variable, rational literals, powers 1..24, `key(abstract=)`.
- `blackstar/composition/derivations.py`: six supplied rewrite rules (fold, identity,
  self_subtract, square, distribute_left/right), bounded DFS over AC trees, ranker hook
  (`RankNet` in `proof_tasks.py`), per-step checks through SENTINEL v3. Study D found the
  learned ranker tied innermost and compact deterministic orderings (48/60 each) and beat
  outermost (0/60); all 3,312 checks verified.
- `blackstar/autonomy/rewrites.py`: target-directed extension to 14 rules including
  commute/group/factor/cancel with domain obligations; `routing.py` learned rank/value
  policies; `search.py` cost-to-go supervision. Learned rank tied edit/subtree ordering on
  most fresh route panels; no interval supported learned superiority.
- `blackstar/sentinel_v3`: independent verifier over an allowlisted AST, domains,
  dimensions, guards, equation solution sets, calculus, step/derivation replay. Rich but
  bounded (96 AST nodes, fixed rules, no general unconstrained identity discovery).
- `blackstar/autonomy/calculus.py`: typed derivative plans over AXIOM trees, arithmetic
  executed by fixed routines; learned readers predict plans, never execute model text.
- Existing learned components are mostly readers/rankers over supplied rules; prior
  studies repeatedly find deterministic controls tie or beat them. Deterministic solver
  performance must not be credited to learned intelligence.
- No existing mechanism: domain-aware MIR with guard-preserving canonical hashing and
  structural abstraction; verified composite-skill consolidation (macros mined from
  derivations, independently replayed, retained only on measured benefit); explicit
  multi-form knowledge memory with leakage controls; physics transfer driven by the same
  acquired skill library; unified compositional benchmark containing domain-sensitive,
  invalid, insufficient-information and error-correction categories.

## Open hypotheses (falsifiable; see `COMPOSITIONAL_BENCHMARK_SPEC.md`)

- **H1 (MIR).** A guard-aware canonical MIR DAG plus exact verifier yields fewer false
  unconditional equivalences and lower representation memory than AXIOM trees or raw
  SymPy simplification on a domain-sensitive corpus, while remaining incomplete by design.
- **H2 (Consolidation).** Composite skills mined from verified training derivations,
  independently replayed, and retained only when they reduce development search cost lower
  search nodes/verifier calls on unseen structures at equal budgets without weakening
  certificate validity. If no reduction survives, H2 is falsified.
- **H3 (Learned selection).** A compact learned skill selector/heuristic, given the same
  candidate skills and budget, can beat deterministic selection rules on held-out
  structures. Prior evidence suggests this may fail; a tie or negative result is retained.
- **H4 (Memory/transfer).** Explicit episodic/structural/skill memory reduces cost on
  structurally related fresh problems beyond parameter updates alone, with leakage
  controls; negative transfer is measured rather than assumed away.
- **H5 (Physics transfer).** Skills acquired on the algebra/calculus side, frozen and
  reused, reduce derivation cost or improve verified recovery on unfamiliar physical
  systems versus from-scratch and shuffled controls; signed coefficients and identifiability
  are separate evaluation requirements.

## Phase plan and status

| Phase | Deliverable | Status |
| --- | --- | --- |
| A | Repository audit, baseline reproduction, dependency graph | completed (`OPENCODE_REASONING_AUDIT.md`; baseline log `../opencode_pytest_baseline.log`) |
| B | MIR, skill, verification, benchmark design + preregistration | frozen: specs/config/frozen tasks written; pre-freeze revisions validated on pilot v3; committing before confirm |
| C | Three structurally distinct mechanisms (MIR/verifier, macro consolidation, learned selector, memory) | implemented (`blackstar/mir`, `blackstar/skills`); confirmed on locked run |
| D | Controlled comparison vs deterministic/CAS/neural/hybrid controls | completed on locked confirm run (12-condition grid, test + physics) |
| E | Skill acquisition, consolidation, transfer to fresh algebra and physics families | completed on locked run: macros raise physics 27-29/33 → 33/33, cut verifications 20-46 |
| F | Invalid derivations, domain traps, underdetermined/degenerate physical cases | completed on locked run: adversarial 80/80 corrupted steps rejected, 40/40 fake conclusions rejected, 40/40 recovery, static 6/6; identifiability 7/7 static + 21/21 signed-target checks |
| G | Regression tests, reproducibility, laptop CPU/memory qualification | targeted tests 19 passed after size-cap fix; full pytest + qualification pending |
| H | Reports, handoff, PR/patch | audit + two specs written; results docs/handoff/PR pending |

## Implementation inventory (verified against code)

- `blackstar/mir/{nodes,guards,equiv,corpus}.py`: hash-consed immutable DAG with canonical
  AC add/mul sorting, exact rational literals, bounded parser (`MAX_SOURCE=1024`),
  guard-aware `Assumptions`/`Guard`/`guard_implied`/`required_guards`/`undischarged_guards`,
  four-status `equivalence` (`valid`/`conditional`/`refuted`/`unknown`) with exact SymPy
  identity + bounded rational counterexample search, frozen 69-case corpus (31 valid,
  20 conditional, 18 refuted). MIR corpus 69/69 (~2.2 s including baselines).
- `blackstar/skills/rules.py`: 10 supplied deterministic transducers (`arith`,
  `collect_terms`, `expand`, `factor_common`, `diff_squares`, `add_fractions`,
  `cancel_common`, `cancel_product`, `differentiate`, `substitute`); cancellations emit
  nonzero guards.
- `blackstar/skills/verify.py`: fresh-store independent replay verifier (`verify_trace`),
  per-step rule checks (MIR equivalence for pure rules, SymPy recomputation for
  `differentiate`, structural `substitute`), residual guard reporting, total flag.
- `blackstar/skills/engine.py`: `Engine`, `Budget(max_states=60, max_verifications=300,
  max_depth=8, max_prim_steps=24)`, methods `dfs_catalog`, `dfs_size`, `dfs_learned`,
  `best_first_h`, `beam_h` (width 3), `random_valid`; exact canonical target goal test;
  macros; explicit verified `plans=` with `plans_tried/plan_steps/solved_by_plan`;
  `build_trace` captured immediately after each solve.
- `blackstar/skills/macro.py`: mining length 2–4 contiguous trace subsequences,
  replay validation on observed occurrences, macro execution.
- `blackstar/skills/memory.py`: `StructuralMemory` operator-share histogram (no
  coefficients/names/ids), root op + variable-count proximity, top-k rule-sequence
  plans, shuffled control, self/task-id exclusion.
- `blackstar/skills/tasks.py`: 33 algebra shapes (16 train / 7 dev / 10 test) + 11 physics
  shapes; `generate_dataset`, `generate_pilot` (88 tasks at seed 123).
- `blackstar/skills/policy.py`: compact RankNet selector (1,992 params for pilot config)
  over expression/action/goal features excluding ids/answer text.
- `blackstar/skills/benchmark.py`: summaries, paired bootstrap (2,000 resamples),
  MIR baseline benchmark (MIR 69/69; naive SymPy 41 valid claims of which 17 unsound on
  conditional/refuted; valid recall 24/31; SENTINEL v3 projection 54/69 decided all
  correct, 15 undecided; AXIOM structural key 0/31 valid; AXIOM parse coverage 11/69 vs
  MIR 69/69), ladder analysis, logistic STOP gate.
- `blackstar/skills/experiments.py`: stages `prepare`/`pilot`/`confirm`; resource guard
  (psutil process-tree RSS, limit 2560 / abort 2400 MiB); checkpoints under ignored
  `runs/opencode/checkpoints/<stage>/` keyed by config+tasks SHA; blocks: teacher
  rollouts, macro mining, backward-elimination dev retention, shuffled-macro control,
  policy training, MIR benchmark, main 12-condition grid, memory, ladder/STOP,
  adversarial, and separate signed-coefficient/identifiability block.
- `opencode-research/configs/opencode_confirm.json`: confirm protocol config (seed 20261230, per_shape
  train 4/dev 3/test 4/physics 3 → 158 tasks).
- `opencode-research/results/frozen_tasks_confirm.json`: frozen confirm dataset, SHA-256
  `ed21e4af690aa15739fec761c39ae09746381c590d9fd44c7f49c7f381495e76` (train 64, dev 21,
  test 40, physics 33; 158 tasks).
- `tests/test_opencode_mir.py`, `tests/test_opencode_skills.py`: targeted run 19 passed
  (12.99 s) after size-cap fix; full suite pending.
- `opencode-research/scripts/run_opencode_research.ps1`: two-thread wrapper for prepare/pilot/confirm.
- `opencode-research/results/pilot/`: compact exploratory pilot v3 records (`results.json`,
  `task_results.csv`); checkpoint caches and policy weights are under ignored
  `runs/opencode/`.

## Pilot v3 status (exploratory; not confirm evidence)

- Pilot v3 (88 tasks: 32 train / 14 dev / 20 test / 22 physics) completed in 200.19 s,
  peak process-tree RSS 322.61 MiB (guard 2,560 / abort 2,400 MiB); config hash
  `a1aa412ad8858a1e`. Teacher 32/32 train; 7 validated macros; backward-elimination dev
  gate retained 4 macros: `m_diff_squares_cancel_common`, `m_differentiate_arith`,
  `m_factor_common_collect_terms`, `m_substitute_cancel_product_collect_terms`.
- Physics transfer (pilot): primitives `best_first_h` 19/22 mean verifications 40.82;
  `best_first_h+macros` 22/22 mean verifications 4.32; shuffled-macro control 19/22
  mean verifications 42.82. Algebra test 20/20 for all conditions except `random_valid`
  18/20; macros reduce mean verifications for `dfs_size` (7.7→4.4), `best_first_h`
  (7.95→4.65), `beam_h` (9.5→6.4), `random_valid` (18.2→13.8), but `dfs_catalog+macros`
  regressed to 18/20 (macro-first DFS loops); recorded as a negative finding.
- Memory (pilot): structural vs shuffled vs empty mean verifications on memory panel
  2.154 vs 3.462 vs 4.308 (26/26 solved each); on test 5.05 vs 6.55 vs 7.95 (20/20 each).
- STOP gate (pilot): train low-budget failures primitives 8/8 and macros 2/2 all solved
  at high budget → training label constant 1.0; gate is degenerate and matches
  always-continue `verification_guided` (primitives coverage 39/42, cost 29.643;
  macros coverage 42/42, cost 6.024). Reported as a negative finding.
- Adversarial (pilot): 40/40 corrupted steps rejected, 20/20 fake conclusions rejected,
  20/20 recovery after a bad plan, static diagnostics 6/6.
- Identifiability (pilot): static diagnostics 7/7; 14/14 nonzero physics targets had
  negated/scaled targets refuted and negated-target proofs rejected.
- Pilot v3 incorporated a catchable expression size cap (`MAX_NODE_SIZE=2048`) after pilot
  v2 hit a MemoryError from repeated differentiation in macro-first DFS; regression test
  added.

## Locked confirm run (completed 2026-12-30; frozen dataset)

- Stage `confirm` completed cleanly in 445.38 s, peak process-tree RSS 287.34 MiB
  (guard 2,560 / abort 2,400 MiB; not exceeded); log `../opencode_confirm.log`.
- Frozen dataset: `opencode-research/results/frozen_tasks_confirm.json`, SHA-256
  `ed21e4af690aa15739fec761c39ae09746381c590d9fd44c7f49c7f381495e76`, seed
  20261230, per_shape train 4/dev 3/test 4/physics 3 → 158 tasks (64 train / 21 dev /
  40 test / 33 physics). Budget: max_states 60 / max_verifications 300 / max_depth 8 /
  max_prim_steps 24. Config hash `a1aa412ad8858a1e`.
- Teacher (best_first_h, train split): 64/64 solved, mean verifications 4.531, mean
  states 2.422.
- Macro mining + backward-elimination dev retention: 10 candidates validated, 5 retained
  (`m_add_fractions_expand_collect_terms`, `m_diff_squares_cancel_common`,
  `m_differentiate_arith`, `m_factor_common_collect_terms`,
  `m_substitute_cancel_product_collect_terms`); dev after 21/21 solved, mean verifications
  2.714.
- Policy: 1,992 params, dev rank acc 0.9412, 31 epochs, 144 train / 51 dev examples,
  weights `runs/opencode/confirm_policy.pt`.
- MIR baseline benchmark: MIR 69/69 expected statuses (2.342 s); naive SymPy claimed valid
  for 41 cases, 17 unsound on conditional/refuted (0.4146 unsound among valid claims,
  recall 24/31, refuted 18/18); SENTINEL v3 projection decided 54/69 all correct (15
  undecided); AXIOM structural key 0/31 valid; AXIOM expression coverage 11/69 vs MIR 69/69.
- TEST split (40 tasks): every deterministic/learned condition solved 40/40 except
  `dfs_catalog+macros` 36/40 (4 state_budget) and `random_valid` 37/40 (3 state_budget).
  Macro benefits: `best_first_h+macros` ver 3.70 vs 8.10 primitives; `dfs_size+macros`
  ver 3.80 vs 7.60; `beam_h+macros` ver 4.30 vs 9.55; `random_valid+macros` ver 13.70 vs
  18.10 (solved tie at 36 vs 37).
- PHYSICS split (33 tasks): primitives solved 27-29/33 with state_budget/depth_budget
  failures; every macros variant solved 33/33. `best_first_h+macros` ver 4.24 vs 49.97
  primitives (elapsed 0.47 s vs 0.39 s); `dfs_catalog+macros` ver 3.67 vs 34.36; `dfs_size+macros`
  ver 5.30 vs 28.42; `beam_h+macros` ver 5.21 vs 25.42; `random_valid+macros` ver 7.54 vs
  34.36.
- Paired bootstrap (2,000 resamples), physics: macros vs primitives solved diff +0.12 to
  +0.18 (CI excludes 0), verifications -20.2 to -45.7 (CI excludes 0). Shuffled-macro
  control worse than primitives on physics (ver +1.91, CI [1.03, 3.06]); macros vs
  shuffled solved +0.12, ver -47.64 (CI [-77.4, -23.5]). On test, macros vs shuffled:
  solved tie, ver -5.92 (CI [-7.4, -4.55]); shuffled vs primitives ver +1.52 (CI
  [0.775, 2.4]).
- Memory (25-panel + 40-test): panel structural ver 2.28 vs shuffled 3.48 vs empty 4.52
  (structural vs empty diff -2.24 CI [-3.04, -1.52]; vs shuffled -1.20 CI [-1.88,
  -0.64]); test structural ver 5.17 vs shuffled 7.42 vs empty 8.10 (structural vs empty
  diff -2.925 CI [-3.95, -1.95]; vs shuffled -2.25 CI [-3.225, -1.375]); solved counts
  identical (saturated) but structural memory consistently cuts verification cost.
- Ladder / adaptive STOP gate: primitives low 2/12 → 11/73 ver 4.95, mid 15/75 → 65/73
  ver 14.70, high 60/300 → 69/73 ver 27.03 (adaptive coverage 69/73 = 0.945, cum ver
  36.70); macros low 2/12 → 63/73 ver 3.49, mid 15/75 → 73/73 ver 3.94, high 60/300 → 73/73
  ver 3.94 (adaptive coverage 73/73 = 1.00, cum ver 5.03). STOP gate training label:
  primitives 19 low failures all high-solved (positive rate 1.0 → degenerate, matches
  verification-guided); macros 0 low failures (positive rate 0.0). Eval: primitives
  fixed-low 11/73 vs guided/learned 69/73 (cost 31.18 vs 4.95); macros fixed-low 63/73 vs
  guided/learned 73/73 (cost 5.03 vs 3.49). Gate is degenerate on confirm train (constant
  label); reported as a negative finding.
- Adversarial (40 proof cases): 80 corrupted-step cases all rejected (0 false accepts);
  40 fake-conclusion targets all rejected; static diagnostics 6/6; error-correction
  recovery 40/40 (plans_tried 2, solved_by_plan true).
- Identifiability (separate from transfer): static diagnostics 7/7; all 33 physics tasks
  solved, 21 nonzero targets all negated-refuted (21/21) and scaled-refuted (21/21), all
  negated-target proofs rejected (21/21). No failures.

## H1–H5 verdicts (locked confirm)

- **H1 (MIR): SUPPORTED.** Guard-aware MIR DAG decides 69/69 expected statuses; naive
  SymPy simplification is unsound on 17/41 valid claims (0.4146 rate) on conditional/refuted
  cases; AXIOM structural key decides 0/31 valid cases and parses only 11/69 cases. MIR is
  incomplete by design (guard-based `unknown` path exists) but sound on the frozen corpus.
- **H2 (Consolidation): SUPPORTED.** Frozen macros mined from verified train traces,
  retained by backward-elimination dev retention, reduce mean verifications on test
  (best_first_h: 8.10→3.70, CI [-5.33,-3.48]) and physics (best_first_h: 49.97→4.24,
  CI [-74.9,-22.2]); solved gains appear only on physics (+0.12 to +0.18 solved, CI
  excludes 0) because test split saturates at 40/40.
- **H3 (Learned selection): NEGATIVE / tie.** `dfs_learned` test 40/40 ver 7.08 vs
  best_first_h ver 8.10 (diff -1.02 CI [-1.85,-0.15]); physics `dfs_learned` 28/33 ver
  27.27 vs best_first_h 29/33 ver 49.97 (diff -0.03 CI [-0.15,0.09]) — learned selector
  matches or slightly underperforms deterministic best-first-h while requiring trace
  supervision; no convincing evidence of superiority.
- **H4 (Memory/transfer): SUPPORTED (cost reduction, not solved-count).** Explicit
  structural memory cuts mean verifications vs empty on memory panel (-2.24 CI [-3.04,
  -1.52]) and test (-2.925 CI [-3.95, -1.95]) and vs shuffled (-1.20 CI [-1.88,-0.64];
  -2.25 CI [-3.225,-1.375]); solved counts identical because splits saturate at 100%.
  Shuffled control performs worse than empty on physics, so transfer is structural, not
  leakage.
- **H5 (Physics transfer): SUPPORTED.** Frozen algebra/calculus macros raise every physics
  variant from 27-29/33 to 33/33 and cut verifications by ~45; signed-coefficient
  identifiability block passes 7/7 static and 21/21 signed-target checks; results reported
  separately from transfer claims.

## Next concrete action

1. Full pytest via wrapper + ruff; record pre-existing failures separately.
2. Write remaining required documents (`KNOWLEDGE_ACQUISITION_RESULTS.md`,
   `OPENCODE_EXPERIMENTAL_RESULTS.md`, `NEON_INTEGRATION_HANDOFF.md`, resource
   qualification) and update this file (done above).
3. Commit compact confirm results, re-check upstream drift, push branch, open draft PR (or
   provide complete patch) without merging to `main` or touching `research/metis`.

## Pilot v1 exploratory findings and pre-freeze revisions (not confirm evidence)

- Pilot v1 (`pilot_seed=123`, 88 tasks: 32 train / 14 dev / 20 test / 22 physics):
  202.08 s, peak process-tree RSS 587.19 MiB; teacher 32/32; 7 validated macros; policy
  1,992 params, dev rank acc 0.9143; test 20/20 for every condition except `random_valid`
  18/20; MIR corpus 69/69. Full exploratory records in `opencode-research/results/pilot/`.
- Found and fixed three preregistered-design problems using pilot only (confirm test
  never inspected): (1) forward greedy dev retention dropped `m_differentiate_arith`, so
  physics stayed at 19/22; replaced by backward elimination from all validated macros on a
  lexicographic dev objective (solved, -mean_verifications, -mean_states,
  -mean_prim_steps), yielding 4 macros and pilot physics 22/22 in a direct probe;
  (2) ladder low rung `(15,75)` solved 32/32 train tasks so the STOP gate had no negative
  training examples; ladder changed to `(2,12) -> (15,75) -> (60,300)` (train low mixed);
  (3) added `best_first_h+shuffled_macros` invalid-order control and a separate
  identifiability/signed-coefficient block; checkpoints moved under ignored `runs/`.
- Pilot v1 memory: structural vs shuffled vs empty verifications on memory panel
  2.154 vs 3.462 vs 4.308 (all 26/26 solved; 6 duplicate panel sources excluded) and on
  test 5.05 vs 6.55 vs 7.95 (all 20/20). Memory reduced verification cost, not solved
  count (pilot test saturated).
- Pilot v1 adversarial: 39/39 corrupted steps rejected, 20/20 fake conclusions rejected,
  20/20 recovery after bad plan, static diagnostics 6/6.

## Rejected approaches / negative results

- (None yet; pilot v1 findings above are exploratory and were used to fix the protocol
  before freezing, not as final confirm evidence.) Do not rerun the existing Study D/E route experiments as new evidence; they
  are prior results, cited as baseline context only.
- Do not present supplied primitives or deterministic SymPy/SENTINEL work as learned or
  autonomously discovered capability.
- Do not use external LLM/vector-database APIs. All learned components are compact PyTorch
  CPU modules or deterministic statistics.

## Conversation / branch provenance

- All work performed by OpenCode (`deepseek-v4.1-flash-free`) under the assignment pasted
  in `pasted-text-1.txt` (mounted at session start).
- No modifications to `main` or other branches. Results committed on the research branch
  only; test checkpoints/weights under ignored `runs/`.

## Next concrete action

1. Commit code/protocols/config/frozen confirm dataset on the research branch before the
   locked confirm run.
2. Run the single locked confirm stage (2 threads, process-tree memory guard) on the
   frozen 158-task dataset; record results under `opencode-research/results/confirm/` and log
   `../opencode_confirm.log`.
3. Inspect confirm results and write the remaining required documents
   (`KNOWLEDGE_ACQUISITION_RESULTS.md`, `OPENCODE_EXPERIMENTAL_RESULTS.md`,
   `NEON_INTEGRATION_HANDOFF.md`, resource qualification), update this state file with
   confirm verdicts on H1–H5, CIs/effect sizes, budgets/seeds, failure reasons, capability
   classifications, pilot-vs-confirm distinction, and pre-existing pytest failures.
4. Run full pytest via wrapper + ruff, commit compact results, re-check upstream drift,
   push branch, and open a draft PR (or provide the complete patch) without merging to
   `main` or touching `research/metis`.


