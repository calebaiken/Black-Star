# Neon Integration Handoff — OpenCode Compositional Intelligence

> Historical record at `25c2b60`. See the [PR 11 audit](PR11_AUDIT.md) for split overlap, corrected grading, current execution instructions and Windows limitations.

Branch: `research/opencode-compositional-intelligence` (baseline `main` `f0c64ca`)
Parallel work: PR #10, branch `research/metis` head `4ee3645685f8dc393b7e62bc222a1863d0eea23f`
(untouched by this investigation; do not merge to main; do not touch `research/metis`).

This document summarizes the OpenCode research branch for Gemini Neon's METIS integration:
what was built, what was measured, what can be reused, and the explicit interfaces.

---

## 1. Scope and boundaries

- This branch never modifies `main` or any other research branch.
- PR #10 (`research/metis`, head `4ee3645`) is Neon's and remains untouched.
- All new work is committed on `research/opencode-compositional-intelligence` only.
- Checkpoints, policy weights, and logs live under ignored `runs/`; compact results and
  the frozen dataset are committed under `opencode-research/results/`.
- CPU-only, 2 threads, ~2,560 MiB guard; single process.

---

## 2. What was built (reusable for METIS)

### `blackstar/mir/` — Guard-aware mathematical intermediate representation

- `Store`: hash-consed immutable DAG with canonical AC add/mul sorting, exact rational
  literals, bounded parser (`MAX_SOURCE=1024`), catchable expression size cap
  (`MAX_NODE_SIZE=2048`).
- `Assumptions`/`Guard`/`guard_implied`/`required_guards`/`undischarged_guards`:
  domain-aware guard reasoning (div `!=0`, sqrt `>=0`, log `>0`, pow `k<=0` → `!=0`).
- `equivalence()`: four-status (`valid`/`conditional`/`refuted`/`unknown`) with exact
  SymPy identity + bounded rational counterexample search; intentionally incomplete by
  design.
- Frozen 69-case corpus: 31 valid, 20 conditional, 18 refuted; MIR decides 69/69 expected
  statuses (~2.2 s including baselines).

Reusable interface: `from blackstar.mir import Store, parse, equivalence, Assumptions,
required_guards, undischarged_guards, guard_implied`.

### `blackstar/skills/rules.py` — 10 supplied deterministic primitives

`arith`, `collect_terms`, `expand`, `factor_common`, `diff_squares`, `add_fractions`,
`cancel_common`, `cancel_product`, `differentiate`, `substitute`. Cancellations emit
nonzero guards. Each is a pure transducer over the MIR store; `Action` carries rule,
guards, var, target, replacement.

### `blackstar/skills/verify.py` — Independent replay verifier

`verify_trace(source, target, steps, assumptions)` replays each step in a fresh store,
checks MIR equivalence for pure rules / SymPy recomputation for `differentiate` /
structural `substitute`, discharges guards, and returns `ok`/`total`/residual guards.
Never trusts engine flags.

### `blackstar/skills/engine.py` — Bounded search with verified plans

`Engine(Budget(...))` with methods `dfs_catalog`, `dfs_size`, `dfs_learned`, `best_first_h`,
`beam_h` (width 3), `random_valid`. Exact canonical target goal test (not semantic
equivalence). Supports explicit `plans=` (verified step-by-step within same budget) with
`plans_tried`/`plan_steps`/`solved_by_plan`; `build_trace(task, result)` must be called
immediately after each solve; `last_store` property.

### `blackstar/skills/macro.py` — Composite skill mining

Mines length-2–4 contiguous rule subsequences from verified traces; validates by replay on
observed occurrences; `Macro` dataclass (name, rules, support_groups, support_tasks,
occurrences, validated_occurrences, validation_ok).

### `blackstar/skills/memory.py` — Explicit structural memory

`StructuralMemory`: operator-share histogram of source (no coefficients/names/ids), root
op + variable-count proximity, top-k rule-sequence plans, shuffled control, self/task-id
exclusion. Plans are verified by the engine within the same budget.

### `blackstar/skills/policy.py` — Compact learned selector

RankNet (1,992 params, hidden 24, seed 7) over expression/action/goal features excluding
ids/answer text. `train_ranknet` / `LearnedPolicy` / `action_features`.

### `blackstar/skills/tasks.py` — Frozen task generators

33 algebra shapes (16 train / 7 dev / 10 test) + 11 physics shapes; `generate_dataset`,
`generate_pilot`; `materialize_task`.

### `blackstar/skills/experiments.py` — Reproducible pipeline

Stages `prepare`/`pilot`/`confirm`; resource guard (psutil process-tree RSS); checkpoints
keyed by config+tasks SHA; 10 pipeline blocks (teacher, macro mining, backward-elimination
retention, shuffled-macro control, policy, MIR benchmark, 12-condition grid, memory,
ladder/STOP, adversarial, identifiability). Writes `results.json` + `task_results.csv`.

### `opencode-research/configs/opencode_confirm.json` — Frozen confirm config

Seed 20261230, per_shape train4/dev3/test4/physics3 (158 tasks), budget 60/300/8/24,
teacher best_first_h, beam width 3, macro mining 2–4/1/3/24/24, policy hidden24/epochs180/
patience30/lr0.003/wd0.0001/seed7, memory k4/panel_seed20261231/shuffle_seed0, ladder
`[[2,12],[15,75],[60,300]]`, threads 2, memory limits 2560/2400 MiB.

---

## 3. Key measured results (locked confirm, 158 tasks)

| Result | Value |
|---|---|
| Teacher train | 64/64, mean ver 4.531 |
| MIR corpus | 69/69 expected statuses |
| Naive SymPy unsound valid claims | 17/41 (0.4146) |
| SENTINEL v3 decided | 54/69 all correct, 15 undecided |
| Test (40): all conditions except `dfs_catalog+macros` 36/40, `random_valid` 37/40 | 40/40 saturated |
| Physics primitives | 27-29/33 with state/depth budget failures |
| Physics +macros | **33/33** all variants; ver cuts 20-46 (CI excludes 0) |
| Physics best_first_h+macros | ver 4.24 vs 49.97 primitives |
| Macros vs shuffled (physics) | solved +0.12, ver -47.64 (CI [-77.4,-23.5]) |
| Memory structural vs empty (test) | ver -2.925 (CI [-3.95,-1.95]) |
| Memory structural vs shuffled (test) | ver -2.25 (CI [-3.225,-1.375]) |
| Learned selector `dfs_learned` vs best_first_h | tie/slight negative (physics 28/33 vs 29/33) |
| STOP gate | degenerate (constant training label); reported as negative finding |
| Adversarial | 80/80 corrupted steps rejected, 40/40 fake conclusions rejected, 40/40 recovery |
| Identifiability | 7/7 static, 21/21 signed-target checks |
| Peak RSS | 287.34 MiB (guard 2,560 MiB) |
| Elapsed | 445.38 s |

---

## 4. Recommended integration points for METIS

1. **Guard-aware equivalence** (`blackstar.mir.equivalence`): use as a sound,
   assumption-sensitive identity checker where raw SymPy simplification is unsound
   (17/41 unsound valid claims measured). Four-status output supports `conditional`
   handling.

2. **Verified primitive skills** (`blackstar.skills.rules` + `verify`): deterministic
   calculus/algebra transducers with independent replay; suitable as the action set for a
   learned strategy selector.

3. **Macro consolidation** (`blackstar.skills.macro` + engine `plans=`): mine reusable
   composite skills from verified traces, validate by replay, retain only on measured dev
   benefit. Physics transfer shows macros cut verifications ~45× and raise solved 27-29/33
   → 33/33.

4. **Explicit structural memory** (`blackstar.skills.memory`): leakage-controlled memory
   (no coefficients/names/ids) with shuffled control; useful for transferring verified
   rule sequences across structurally related problems.

5. **Learned selector** (`blackstar.skills.policy`): compact RankNet; on this task set it
   ties or slightly underperforms deterministic best_first_h — treat as a baseline, not a
   presumed improvement.

6. **Adversarial/domain diagnostics**: corrupted-step rejection, fake-conclusion
   rejection, static domain traps, error-correction recovery — reusable as an integrity
   test suite for any verifier integration.

---

## 5. What NOT to assume

- Do not attribute deterministic solver/SymPy/SENTINEL performance to learned
  intelligence.
- Do not present the learned selector as superior to deterministic controls on this task
  set (measured tie/slight negative).
- Do not claim full physical-law identifiability; the identifiability block checks
  sign/scale sensitivity and guard obligations only.
- Do not use external LLM/vector-database APIs; all learned components are compact PyTorch
  CPU modules or deterministic statistics.
- The STOP gate is degenerate on this task set (constant training label); do not present
  it as a working adaptive policy without redesigning the ladder/training data.

---

## 6. Handoff artifacts

| Artifact | Path |
|---|---|
| MIR package | `blackstar/mir/` |
| Skills package | `blackstar/skills/` |
| Confirm config | `opencode-research/configs/opencode_confirm.json` |
| Frozen dataset | `opencode-research/results/frozen_tasks_confirm.json` |
| Locked confirm results | `opencode-research/results/confirm/results.json` + `task_results.csv` |
| Exploratory pilot results | `opencode-research/results/pilot/results.json` + `task_results.csv` |
| Specs | `MATHEMATICAL_REASONING_SPEC.md`, `COMPOSITIONAL_BENCHMARK_SPEC.md` |
| Audit | `OPENCODE_REASONING_AUDIT.md` |
| Research state | `OPENCODE_RESEARCH_STATE.md` |
| Test wrapper | `opencode-research/scripts/run_opencode_research.ps1` |
| Tests | `tests/test_opencode_mir.py`, `tests/test_opencode_skills.py` |

---

## 7. Reproduction

```powershell
.\opencode-research\scripts\run_opencode_research.ps1 -Stage confirm -Config opencode-research/configs/opencode_confirm.json
    -Frozen opencode-research/results/frozen_tasks_confirm.json
```

Equivalent raw command sets `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`,
`OPENBLAS_NUM_THREADS=2`, then runs `.venv\Scripts\python.exe -u -m
blackstar.skills.experiments --stage confirm`. Checkpoints under ignored
`runs/opencode/checkpoints/confirm/`; compact results under `opencode-research/results/confirm/`.


