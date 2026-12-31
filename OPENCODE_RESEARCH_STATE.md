# OpenCode compositional intelligence — research state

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
| C | Three structurally distinct mechanisms (MIR/verifier, macro consolidation, learned selector, memory) | implemented and validated on pilot v3 (`blackstar/mir`, `blackstar/skills`); confirm pending |
| D | Controlled comparison vs deterministic/CAS/neural/hybrid controls | pilot v3 completed with revised gate/shuffled control; confirm not started |
| E | Skill acquisition, consolidation, transfer to fresh algebra and physics families | pilot v3: backward gate retains 4 macros and raises pilot physics 19/22→22/22; confirm pending |
| F | Invalid derivations, domain traps, underdetermined/degenerate physical cases | pilot v3: adversarial 40/40 corrupted steps rejected, 20/20 fake conclusions rejected, 20/20 recovery, static 6/6; identifiability 7/7 static + 14/14 signed-target checks; confirm pending |
| G | Regression tests, reproducibility, laptop CPU/memory qualification | targeted tests 19 passed (13s) after size-cap fix; full pytest + qualification pending |
| H | Reports, handoff, PR/patch | audit + two specs + state written; results docs/handoff/PR pending |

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
- `configs/opencode_confirm.json`: confirm protocol config (seed 20261230, per_shape
  train 4/dev 3/test 4/physics 3 → 158 tasks).
- `results/opencode/frozen_tasks_confirm.json`: frozen confirm dataset, SHA-256
  `ed21e4af690aa15739fec761c39ae09746381c590d9fd44c7f49c7f381495e76` (train 64, dev 21,
  test 40, physics 33; 158 tasks).
- `tests/test_opencode_mir.py`, `tests/test_opencode_skills.py`: targeted run 19 passed
  (12.99 s) after size-cap fix; full suite pending.
- `scripts/run_opencode_research.ps1`: two-thread wrapper for prepare/pilot/confirm.
- `results/opencode/pilot/`: compact exploratory pilot v3 records (`results.json`,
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
  regressed to 18/20 (macro-first DFS loops); this is recorded as a negative finding.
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

## Pilot v1 exploratory findings and pre-freeze revisions (not confirm evidence)

- Pilot v1 (`pilot_seed=123`, 88 tasks: 32 train / 14 dev / 20 test / 22 physics):
  202.08 s, peak process-tree RSS 587.19 MiB; teacher 32/32; 7 validated macros; policy
  1,992 params, dev rank acc 0.9143; test 20/20 for every condition except `random_valid`
  18/20; MIR corpus 69/69. Full exploratory records in `results/opencode/pilot/`.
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
   frozen 158-task dataset; record results under `results/opencode/confirm/` and log
   `../opencode_confirm.log`.
3. Inspect confirm results and write the remaining required documents
   (`KNOWLEDGE_ACQUISITION_RESULTS.md`, `OPENCODE_EXPERIMENTAL_RESULTS.md`,
   `NEON_INTEGRATION_HANDOFF.md`, resource qualification), update this state file with
   confirm verdicts on H1–H5, CIs/effect sizes, budgets/seeds, failure reasons, capability
   classifications, pilot-vs-confirm distinction, and pre-existing pytest failures.
4. Run full pytest via wrapper + ruff, commit compact results, re-check upstream drift,
   push branch, and open a draft PR (or provide the complete patch) without merging to
   `main` or touching `research/metis`.
