# OpenCode Reasoning Audit

> Historical record at `25c2b60`. See the [PR 11 audit](PR11_AUDIT.md) for split overlap, corrected grading, current execution instructions and Windows limitations.

Branch: `research/opencode-compositional-intelligence`, baseline `main`
`f0c64caeff799dd39bf9781b1689ef0a298d783e` (v0.5.0 "Mathematical Transfer").
Audit performed before implementation; all claims below cite files or measured baselines
in this repository. This document distinguishes deterministic/supplied capability,
learned selection, and prior evidence.

## 1. Baseline state of the repository

- Package `blackstar/` (version 0.5.0) with subpackages including `composition`,
  `autonomy`, `sentinel_v3`, `academy`, geometry/dynamics modules, and research
  infrastructure (tests, configs, example scripts).
- Prior research branches merged into `main`: `v0.4-verification`,
  `v0.5-mathematical-transfer`, `research/academy-ii`, `research/academy-ii-followup`,
  `research/geometric-reasoning`, `research/geometric-compositional-intelligence`,
  `research/jepa-auxiliary`, `research/autonomous-compositional-intelligence`,
  `research/mathematical-conjecture-discovery`.
- Parallel open work: PR #10, branch `research/metis`
  (`4ee3645685f8dc393b7e62bc222a1863d0eea23f`), "Add METIS and evaluate learned strategy
  selection for proofs and physics". This branch does not modify, merge, or rebase onto it.
- Repository conventions (`AGENTS.md`): keep CPU defaults practical for an 8 GB laptop;
  keep weights/logs under `runs/`; commit compact measurement records; never execute
  model-emitted expressions; distinguish supplied operations, supervision and solver calls;
  freeze splits before tuning; retain negative results and first scores; report equal
  budgets, failure reasons, abstentions and sample counts.

## 2. Existing mathematical/reasoning components (and their limits)

### 2.1 AXIOM expressions and derivations (`blackstar/composition/`)

- `expressions.py`: `Expr`, a finite real-polynomial ordered binary tree with a single
  lowercase variable, rational literals, powers 1..24, and a configured tree-size budget
  (raises `Unsupported` beyond it). Covers only real polynomial fragments: no general
  rational functions, transcendentals, or domain conditions.
- `derivations.py`: six supplied rewrite rules (`fold`, `identity`, `self_subtract`,
  `square`, `distribute_left`, `distribute_right`), bounded DFS over AC trees, a ranker
  hook (`RankNet` in `proof_tasks.py`), and per-step checks through SENTINEL v3.
- Prior Study D result (cited, not rerun): the learned ranker tied innermost and compact
  deterministic orderings (48/60 each), beat outermost (0/60); all 3,312 checks verified.
  This is a tie for learned selection, not evidence of learned superiority.
- `proof_tasks.py`: benchmark generation and task materialization for the AXIOM system.

### 2.2 Autonomy rewrites/search (`blackstar/autonomy/`)

- `rewrites.py`: target-directed extension to 14 supplied rules including commute/group/
  factor/cancel with domain obligations.
- `routing.py`: learned rank/value policies over the supplied rules.
- `search.py`: cost-to-go supervision for search.
- Prior result: learned ranking tied edit/subtree deterministic orderings on most fresh
  route panels; no confidence interval supported learned superiority.
- `calculus.py`: typed derivative plans over AXIOM trees; arithmetic is executed by fixed
  routines, learned readers predict plans and never execute model text.

### 2.3 SENTINEL v3 (`blackstar/sentinel_v3/`)

- Independent verifier over an allowlisted AST with domains, dimensions, guards, equation
  solution sets, calculus, and step/derivation replay. Rich but bounded (96-node AST,
  fixed rules, no general unconstrained identity discovery).
- Limited to deciding structured check requests; it emits `VERIFIED`,
  `ASSUMPTION_DEPENDENT`, `CONTRADICTED`, `DOMAIN_VIOLATION`, `INCONCLUSIVE`,
  `UNSUPPORTED` (and related) outcomes over its supported fragment.

### 2.4 Existing baseline tests

Fresh `.venv` install (Python 3.14.6, torch 2.16.0+cpu, sympy 1.14.0, numpy 2.6.0,
pytest 9.2.0, ruff 0.17.8, psutil). Baseline `python -m pytest -q` on the unmodified tree:
`7 failed, 1227 passed, 1 skipped in 368.21s` (log `../opencode_pytest_baseline.log`).
Pre-existing failures, unrelated to this branch and recorded separately in
`OPENCODE_EXPERIMENTAL_RESULTS.md`:

- `tests/test_academy_followup_training.py::test_fitting_has_no_panel_imports_or_file_reads`
- `tests/test_academy_ii_analysis.py::test_training_entry_point_never_imports_evaluation`
- `tests/test_geometry_training.py::test_resume_full_state[graph_potential,graph_augmented,harmonic_action_phase,driven_balance]`
- `tests/test_sentinel_v3.py::test_worker_guards`

Two of these are subprocess tests that likely fail because importing Torch on this Windows
machine triggers an access violation at interpreter shutdown (`exit code -1073741819`), a
known environment issue; all new scripts therefore flush and terminate with `os._exit(0)`.

## 3. Gaps targeted by this branch

1. **No guard-aware MIR.** AXIOM has no divisions/transcendentals/domain conditions;
   naive SymPy simplification ignores domain obligations; SENTINEL v3 only handles its
   bounded request fragment. There is no hash-consed canonical representation with explicit
   guards and a four-valued (`valid`/`conditional`/`refuted`/`unknown`) equivalence report.
2. **No verified skill composition/consolidation.** Existing rules are fixed and supplied;
   there is no mining of macros from verified derivations with replay validation and a
   dev retention gate.
3. **Learned selection evidence is consistently null.** Prior results tie deterministic
   controls; this branch retests with a fresh compact selector and pre-committed controls,
   retaining a tie/negative outcome.
4. **No explicit memory with leakage controls.** No nearest-structure episodic index over
   verified rule sequences, no empty/shuffled controls, no source-deduplicated panel.
5. **No unified compositional benchmark** covering algebra/calculus, physics transfer,
   invalid derivations, domain traps, degenerate/underdetermined cases, error correction,
   and adaptive budgets at matched resources.
6. **Physics transfer** has not been evaluated as reuse of *acquired algebra-side skills*
   against from-scratch and shuffled controls; prior physics results are isolated,
   benchmark-specific.

## 4. Measured baseline comparisons used in this branch

### 4.1 MIR corpus (69 frozen domain-sensitive equivalence cases)

| System | Correct / 69 | Decided | Notes |
| --- | --- | --- | --- |
| MIR (this branch) | 69/69 | 69 | 31 valid, 20 conditional, 18 refuted; zero unsound statuses |
| Naive SymPy simplify | — | 41 claimed valid | 17/41 (41.46%) valid claims are unsound on conditional/refuted cases; valid recall 24/31 (77.42%); 18/18 refuted not claimed valid |
| SENTINEL v3 projection | 54/69 | 54 | 54/54 decided correct, 0 unsound; 15 undecided (14 INCONCLUSIVE, 1 UNSUPPORTED) |
| AXIOM structural `key` | 0/31 valid | — | catches only identical forms; refuses/misses non-polynomial cases |
| AXIOM expression coverage | 11/69 cases | — | both sides parse; MIR parses 69/69 |

MIR representation: `Store` hashing makes repeated subexpressions share one node; the
logical tree size can be much larger than the unique node count for iterated reuse
(diagnostic DAG table in `opencode-research/results/*/results.json`).

### 4.2 Existing solver/SENTINEL/primitive baselines

- Supplied deterministic primitives (`arith`, `collect_terms`, etc.) are hand-written
  procedures, not learned skills.
- SENTINEL v3 and SymPy are supplied deterministic verifiers/solvers; their performance is
  never attributed to learned intelligence.
- The pilot (exploratory, seed 123, 88 tasks) established that primitives-only
  `best_first_h`, `beam_h`, `dfs_size` solve all 32 train tasks within budget; on physics,
  primitives-only heuristics sometimes fail coupled/driven derivative tasks due to branch
  ordering while the intended `differentiate,arith` reaches the exact target. These are
  recorded as exploratory baseline, not confirm evidence.

## 5. Scope boundaries and integrity rules

- No external LLM or vector-database APIs; no network calls in experiments.
- Weights and transient checkpoints only under ignored `runs/`; compact results committed
  under `opencode-research/results/`.
- No changes to `main`, `research/metis`, or any other branch/PR.
- All preregistered protocols, frozen configs and dataset hashes are committed before the
  locked confirm run; the pilot is explicitly separate and never counted as confirm.
- Negative results, ties, pre-existing failures, resource peaks and failure reasons are
  reported as measured.


