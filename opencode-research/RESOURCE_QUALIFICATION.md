# Resource Qualification — OpenCode Compositional Intelligence

> Historical record at `25c2b60`. See the [PR 11 audit](PR11_AUDIT.md) for split overlap, corrected grading, current execution instructions and Windows limitations.

Branch: `research/opencode-compositional-intelligence` (baseline `main` `f0c64ca`)
Protocol: `opencode-compositional-intelligence-v1`

This report documents the execution environment, resource guard behavior, and measured
resource usage for the locked confirm run and pilot v3 run on a CPU-only Windows laptop.

---

## 1. Execution environment

| Item | Value |
|---|---|
| OS | Windows 11 |
| Shell | PowerShell via agent shell tool |
| Repository root | `C:\Users\blith\OneDrive\Documents\Default Project\Black-Star` |
| Python | `.venv\Scripts\python.exe` (Python 3.14.6) |
| Key packages | torch 2.16.0+cpu, sympy 1.14.0, pytest 9.2.0, ruff 0.17.8, numpy 2.6.0, scipy, psutil |
| Install mode | editable (`-e ".[dev,research]"`) |
| Threads | 2 (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`) |
| Process model | Single process per experiment; no concurrent heavy jobs |

---

## 2. Resource policy

- Memory guard: process-tree RSS limit 2,560 MiB, abort threshold 2,400 MiB. The guard
  samples process + child RSS each task; raises `MemoryError` above the abort threshold.
- Checkpoints and policy weights under ignored `runs/opencode/` (excluded from git via
  `.gitignore`).
- Compact results only under `opencode-research/results/<stage>/`.
- Torch import causes a Windows access violation at interpreter shutdown (exit code
  -1073741819); every Python invocation flushes output and ends with `os._exit(0)`;
  pytest is run via a wrapper calling `pytest.main` then `os._exit(code)`.

---

## 3. Measured resource usage

### Locked confirm run (158 tasks, 12 conditions × test/physics + memory + ladder +
adversarial + identifiability)

| Metric | Value |
|---|---|
| Elapsed | 445.38 s (~7.4 min) |
| Peak process-tree RSS | 287.34 MiB |
| Guard samples | 2,889 |
| Limit | 2,560 MiB |
| Abort threshold | 2,400 MiB |
| Guard exceeded | false |
| OOM / MemoryError | none |

The confirm run used ~11% of the memory guard; no memory pressure observed.

### Pilot v3 run (88 tasks, same 10-block pipeline)

| Metric | Value |
|---|---|
| Elapsed | 200.19 s |
| Peak process-tree RSS | 322.61 MiB |
| Guard exceeded | false |
| OOM / MemoryError | none |

### Pilot v2 (pre-fix, crashed)

| Metric | Value |
|---|---|
| Result | Crashed with `MemoryError` in `dfs_catalog+macros` |
| Cause | Repeated differentiation blow-up in macro-first DFS (e.g. derivative sizes
  26→97→498→3659→37302 on `(x**2+1)/(x-4)`); `MemoryError` escaped `raw_actions` |
| Fix | Catchable expression size cap `MAX_NODE_SIZE=2048` in `Store._nary`/`_add` raising
  `MIRError`; `raw_actions` and `apply_macro` catch `MIRError` and skip oversized
  candidates |

### Baseline pytest (pre-existing, unrelated to new code)

| Metric | Value |
|---|---|
| Result | 7 failed, 1227 passed, 1 skipped in 368.21 s |
| Pre-existing failures | `test_academy_followup_training.py::test_fitting_has_no_panel_imports_or_file_reads`,
  `test_academy_ii_analysis.py::test_training_entry_point_never_imports_evaluation`,
  `test_geometry_training.py::test_resume_full_state[graph_potential,graph_augmented,
  harmonic_action_phase,driven_balance]`, `test_sentinel_v3.py::test_worker_guards` |
| Likely cause | Torch shutdown access violation / subprocess import patterns |

---

## 4. Size-cap regression test

Added `test_size_cap_keeps_derivative_macro_search_bounded` in
`tests/test_opencode_skills.py`: builds task `(x**2 + 1)/(x - 4)` with macro
`m_differentiate_arith`, asserts `dfs_catalog` ends with an allowed bounded reason and
`best_first_h+macro` solves verified. Targeted tests pass (19 passed, 12.99 s).

---

## 5. Reproduction of resource measurement

```powershell
.\opencode-research\scripts\run_opencode_research.ps1 -Stage confirm -Config opencode-research/configs/opencode_confirm.json
    -Frozen opencode-research/results/frozen_tasks_confirm.json
```

Resource summary is written to `opencode-research/results/confirm/results.json` under `resource`
(`peak_process_tree_rss_mib`, `samples`, `limit_mib`, `abort_mib`, `exceeded`,
`elapsed_s`).


