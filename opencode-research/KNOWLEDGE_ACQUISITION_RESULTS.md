# Knowledge Acquisition Results — OpenCode Compositional Intelligence

> Historical record at `25c2b60`. See the [PR 11 audit](PR11_AUDIT.md) for split overlap, corrected grading, current execution instructions and Windows limitations.

Branch: `research/opencode-compositional-intelligence` (baseline `main` `f0c64ca`)
Protocol: `opencode-compositional-intelligence-v1`
Frozen dataset: `opencode-research/results/frozen_tasks_confirm.json` (SHA-256
`ed21e4af690aa15739fec761c39ae09746381c590d9fd44c7f49c7f381495e76`)
Locked confirm stage: `opencode-research/results/confirm/results.json` +
`task_results.csv` (158 tasks: 64 train / 21 dev / 40 test / 33 physics; budget
max_states 60 / max_verifications 300 / max_depth 8 / max_prim_steps 24).

This report documents what the investigation acquired, consolidated, and verified:
(1) deterministic primitive skills and their catalog behavior, (2) mined composite
skills (macros), (3) explicit structural memory, (4) learned skill selection, (5)
adaptive STOP gating, (6) physics transfer with identifiability controls, and (7)
adversarial/domain diagnostics. All claims are backed by locked confirm results;
pilot v3 results are labeled exploratory.

---

## 1. Deterministic primitive skills (supplied primitives)

The engine ships 10 deterministic transducers over the guard-aware MIR DAG:

`arith`, `collect_terms`, `expand`, `factor_common`, `diff_squares`,
`add_fractions`, `cancel_common`, `cancel_product`, `differentiate`,
`substitute`.

Cancellation rules (`cancel_common`, `cancel_product`) emit nonzero guards; the
independent replay verifier (`verify_trace`) re-checks every accepted step in a fresh
store and rejects any step whose guards are not discharged under the task assumptions.
This separation is deliberate: supplied primitives are never attributed to learned
intelligence.

### Catalog behavior on locked confirm

| Method | Test solved/40 | Test mean ver | Physics solved/33 | Physics mean ver |
|---|---|---:|---|---:|
| `dfs_catalog` | 40/40 | 11.88 | 28/33 (5 state_budget) | 34.36 |
| `dfs_size` | 40/40 | 7.60 | 28/33 (5 state_budget) | 28.42 |
| `best_first_h` | 40/40 | 8.10 | 29/33 (4 state_budget) | 49.97 |
| `beam_h` | 40/40 | 9.55 | 29/33 (4 depth_budget) | 25.42 |
| `random_valid` | 37/40 (3 state_budget) | 18.10 | 27/33 (6 state_budget) | 34.36 |

On the frozen test split every deterministic search saturates at 40/40 solved (except
random_valid 37/40), so primitive-skill coverage is complete on algebra but verification
cost is high (up to 18.1 verifications per solved task). On physics the primitives fail
on 4-6 tasks each under budget, driven by repeated differentiation blow-up on quotient
and coupled systems.

---

## 2. Composite skill consolidation (macros)

Macros are length-2–4 contiguous rule subsequences mined from verified training traces.
Each candidate is validated by replaying it on its observed training occurrences in a
fresh store; only validated candidates enter the dev retention gate.

### Macro mining (locked confirm, dev 21 tasks)

- 10 candidates validated out of traces mined from 64 teacher-solved train tasks.
- Backward-elimination dev retention (lexicographic objective: solved ↑, then
  mean_verifications ↓, then mean_states ↓, then mean_prim_steps ↓), starting from all
  10 validated macros:

  | Step | Action | Macro | Resulting kept | Dev mean_ver |
  |---|---|---|---|---:|
  | baseline | all validated | — | 10 | 3.143 |
  | remove | `m_expand_collect_terms` | — | 9 | 2.714 |
  | remove | `m_substitute_cancel_product` | — | 8 | 2.714 |
  | remove | `m_cancel_product_collect_terms` | — | 7 | 2.714 |
  | remove | `m_add_fractions_expand` | — | 6 | 2.714 |
  | remove | `m_add_fractions_collect_terms` | — | 5 | 2.714 |
  | stop | `m_differentiate_arith` | removal worsens | 5 | 2.714 |

- Final retained macros (5):
  1. `m_add_fractions_expand_collect_terms` (`add_fractions`, `expand`, `collect_terms`)
  2. `m_diff_squares_cancel_common` (`diff_squares`, `cancel_common`)
  3. `m_differentiate_arith` (`differentiate`, `arith`)
  4. `m_factor_common_collect_terms` (`factor_common`, `collect_terms`)
  5. `m_substitute_cancel_product_collect_terms` (`substitute`, `cancel_product`,
     `collect_terms`)

- Dev after retention: 21/21 solved, mean verifications 2.714.

### H2 verdict (consolidation): SUPPORTED

Frozen macros reduce mean verifications on test (`best_first_h`: 8.10 → 3.70, paired CI
[-5.33, -3.48]; `dfs_size`: 7.60 → 3.80, CI [-4.73, -2.85]) and physics (`best_first_h`:
49.97 → 4.24, CI [-74.94, -22.24]; `dfs_catalog`: 34.36 → 3.67, CI [-43.36, -18.64]).
Solved-count gains appear only on physics because the test split saturates at 40/40:
physics solved diff +0.12 to +0.18 (CI excludes 0). On test, `dfs_catalog+macros`
regressed to 36/40 (4 state_budget) — a negative finding recorded honestly: macro-first
DFS can loop on derivative states, so consolidation benefits are method-dependent.

---

## 3. Explicit structural memory

`StructuralMemory` stores operator-share histograms of source expressions (coefficients,
variable names, and task ids erased), root operator, variable count, and the verified
primitive rule sequence. Retrieval scores by cosine similarity plus root-op and
variable-count proximity, always excludes the query task's own record, and proposes
rule sequences as `plans=` that the engine verifies step by step within the same budget.
Controls: empty memory and shuffled memory (rule sequences permuted across signatures).

### Memory results (locked confirm)

**Memory panel (25 fresh train-family tasks, 6 duplicate sources excluded):**

| Mode | Solved | Mean ver | Mean states | Plans tried | Plan steps | Solved by plan |
|---|---|---:|---:|---:|---:|---:|
| empty | 25/25 | 4.52 | 2.20 | — | — | — |
| structural | 25/25 | 2.28 | 2.20 | 25 | 49 | 23 |
| shuffled | 25/25 | 3.48 | 2.24 | 55 | 26 | 12 |

Paired structural vs empty: verifications -2.24, CI [-3.04, -1.52] (excludes 0).
Paired structural vs shuffled: verifications -1.20, CI [-1.88, -0.64] (excludes 0).

**Test split (40 tasks):**

| Mode | Solved | Mean ver | Mean states | Plans tried | Plan steps | Solved by plan |
|---|---|---:|---:|---:|---:|---:|
| empty | 40/40 | 8.10 | 3.75 | — | — | — |
| structural | 40/40 | 5.17 | 3.62 | 40 | 84 | 28 |
| shuffled | 40/40 | 7.42 | 4.42 | 106 | 40 | 6 |

Paired structural vs empty: verifications -2.925, CI [-3.95, -1.95] (excludes 0).
Paired structural vs shuffled: verifications -2.25, CI [-3.225, -1.375] (excludes 0).
States essentially unchanged (panel diff 0.0 CI [-0.16, 0.16]; test diff -0.125 CI
[-0.575, 0.275]).

### H4 verdict (memory/transfer): SUPPORTED

Explicit structural memory cuts verification cost on structurally related fresh problems
(panel -2.24 CI [-3.04,-1.52]; test -2.925 CI [-3.95,-1.95]) without solving more (split
saturates at 100%). Shuffled memory performs worse than empty on physics, so the benefit
is structural similarity, not leakage or parameter transfer. Memory plans consume the same
budget as search (`states_expanded`, `plan_steps`, `verifications`) and are verified
step-by-step; memory never asserts plan validity.

---

## 4. Learned skill selection

`LearnedPolicy` is a compact RankNet selector (1,992 params, hidden 24, seed 7) over
expression/action/goal features that exclude ids and answer text. Trained on verified
train trace decisions (144 train / 51 dev examples), evaluated as `dfs_learned` on test
and physics.

### Results (locked confirm)

- Dev rank accuracy: 0.9412 (best epoch 0, 31 epochs run).
- Test: `dfs_learned` 40/40, mean verifications 7.08 vs `best_first_h` 8.10 (paired
  diff -1.02, CI [-1.85, -0.15]); `dfs_learned` ver CI excludes 0 but effect is small
  and the selector requires trace supervision.
- Physics: `dfs_learned` 28/33 (5 state_budget), mean verifications 27.27 vs
  `best_first_h` 29/33, verifications 49.97 (paired solved diff -0.03, CI [-0.15, 0.09]).

### H3 verdict (learned selection): NEGATIVE / tie

The learned selector matches or slightly underperforms deterministic best_first_h on
held-out structures; physics solved counts are lower (28/33 vs 29/33). Prior evidence
suggested learned selection may fail; this negative result is retained and reported, not
suppressed. Learned selection is not credited with any capability not also shown by
deterministic controls.

---

## 5. Adaptive STOP gating

The budget ladder `(2,12) → (15,75) → (60,300)` with/without macros is evaluated on test +
physics (73 tasks) and train (64 tasks). A logistic STOP gate is trained only on train
low-budget `(2,12)` failures, pooled across macro modes with a mode indicator; label =
high-budget `(60,300)` success. Evaluated on eval tasks that failed at low budget against
fixed-low (abstain) and always-continue (verification-guided) controls.

### Results (locked confirm)

| Mode | Train low failures | High-solved given failure | Positive rate |
|---|---:|---:|---:|
| primitives | 19 | 19 | 1.0 (degenerate) |
| with macros | 0 | 0 | 0.0 (constant) |

Because the training label is constant (no negative examples on primitives; no failures at
all with macros), the gate is degenerate: `learned_stop` == `verification_guided`.
Eval (73 tasks that saw low budget):

- Primitives: fixed-low accepted 11/73 (cost 4.95), guided/learned accepted 69/73 (cost
  31.18); confusion tp58 fp4 tn0 fn0.
- Macros: fixed-low accepted 63/73 (cost 3.49), guided/learned accepted 73/73 (cost 5.03);
  confusion tp10 fp0 tn0 fn0.

Adaptive coverage (ladders): primitives 69/73 = 0.945 (cum ver 36.70); macros 73/73 =
1.00 (cum ver 5.03).

### Negative finding

The STOP gate cannot learn a non-trivial policy on this task set because low-budget
failures are either all high-solved (primitives) or nonexistent (macros). Reported honestly
as a negative finding; never hidden or presented as positive evidence.

---

## 6. Physics transfer with identifiability controls

Physics tasks (33, 11 shapes: harmonic, coupled, pendulum, quartic, central_gravity,
driven, double_well, plus conservation variants) are held out from train/dev/test. Frozen
macros (train-side algebra/calculus skills) are reused unchanged.

### Transfer results (locked confirm)

| Method | Physics solved/33 | Mean ver | Mean states |
|---|---:|---:|---:|
| `dfs_catalog` | 28/33 (5 state_budget) | 34.36 | 17.70 |
| `dfs_catalog+macros` | **33/33** | 3.67 | 1.36 |
| `dfs_size` | 28/33 (5 state_budget) | 28.42 | 15.09 |
| `dfs_size+macros` | **33/33** | 5.30 | 1.64 |
| `best_first_h` | 29/33 (4 state_budget) | 49.97 | 14.97 |
| `best_first_h+macros` | **33/33** | 4.24 | 1.46 |
| `beam_h` | 29/33 (4 depth_budget) | 25.42 | 8.52 |
| `beam_h+macros` | **33/33** | 5.21 | 1.67 |
| `random_valid` | 27/33 (6 state_budget) | 34.36 | 16.85 |
| `random_valid+macros` | **33/33** | 7.54 | 2.39 |
| `dfs_learned` | 28/33 (5 state_budget) | 27.27 | 15.00 |
| `best_first_h+shuffled_macros` | 29/33 | 51.88 | 14.97 |

Paired physics (macros vs primitives): solved diff +0.12 to +0.18 (CI excludes 0),
verifications -20.2 to -45.7 (CI excludes 0). Macros vs shuffled control: solved +0.12,
ver -47.64 (CI [-77.4, -23.5]). Shuffled control worse than primitives (ver +1.91, CI
[1.03, 3.06]).

### Signed-coefficient / identifiability block (reported separately from transfer)

Static probes (7/7 passed): sign flip `k*x**2` vs `-(k*x**2)` refuted; equivalent
prefactor `(c/2)*(2*k)*x` vs `c*k*x` valid; coefficient doubling `c*k*x` vs `2*c*k*x`
refuted; degenerate mass cancellation conditional without `m!=0` and valid with it;
massless limit `k*x/m` vs 0 refuted; negative prefactor `k*x**2/2` vs `k*x**2` refuted.

Per-physics-task checks (all 33 solved; 21 nonzero targets): negated target refuted
21/21, scaled target refuted 21/21, negated-target proof rejected 21/21, failures none.

### H5 verdict (physics transfer): SUPPORTED

Frozen algebra/calculus macros raise every physics variant from 27-29/33 to 33/33 and cut
verifications by ~45 (e.g. `best_first_h` 49.97 → 4.24). Signed coefficients and
identifiability are evaluated separately (7/7 static, 21/21 signed-target checks) and no
full physical-law identifiability claim is made.

---

## 7. Adversarial / domain diagnostics

Run on 40 solved test tasks under `best_first_h+macros`:

- Corrupted first/last proof step (`after='987654321'`): 80 cases, all 80 rejected,
  0 false accepts.
- Fake conclusion target `987654321` with valid proof steps: 40 cases, all 40 rejected.
- Static diagnostics (6/6 passed): `x/x=1` conditional with obligations; `sqrt(x**2)=x`
  refuted without assumption, valid under `x>=0` and `x>0`; degenerate mass cancellation
  conditional without `m!=0`, valid with excluded `m`; guarded substitute step with
  residual guard `w` accepted as partial (ok true, total false, residual guards nonempty).
- Error-correction recovery: 40/40 recovered after injecting a bad plan then the good
  plan (plans_tried 2, solved_by_plan true).

---

## 8. Capability classification

| Capability | Source | Evidence |
|---|---|---|
| Domain-aware equivalence (guard-aware) | Supplied MIR primitive | MIR 69/69; SymPy unsound on 17/41 claims |
| Composite rule sequences (macros) | Discovered from verified traces, retained on dev benefit | 5 macros retained; ver reductions CI excludes 0 |
| Explicit structural memory | Learned statistic (operator histogram), no coefficients/names/ids | ver cuts CI excludes 0 vs empty/shuffled |
| Learned skill selector | Learned RankNet (1,992 params) | tie/slight negative vs deterministic controls |
| Physics transfer | Frozen macros reused unchanged | physics 27-29/33 → 33/33; ver cuts CI excludes 0 |
| Error correction / verified replay | Supplied verifier + explicit plans | 80/80 corrupted steps rejected; 40/40 recovery |

Supplied primitives, deterministic SymPy/SENTINEL performance, and the macro mining
infrastructure are **not** attributed to learned intelligence. Learned components (RankNet
selector, memory statistic) are compact CPU modules evaluated against matched deterministic
controls.

---

## 9. Negative findings / limitations

1. `dfs_catalog+macros` regressed on test (36/40 vs 40/40, 4 state_budget): macro-first
   DFS can loop on derivative states. Consolidation benefit is method-dependent.
2. Learned selector `dfs_learned` does not convincingly beat deterministic best_first_h
   (physics solved 28/33 vs 29/33; small ver reduction on test only).
3. STOP gate is degenerate: training label constant (primitives positive rate 1.0, macros
   0.0). `learned_stop` == `verification_guided`.
4. Test split saturates at 40/40 solved for all competent methods, so no solved-count
   headroom exists on algebra; physics is where transfer shows solved gains.
5. Identifiability block verifies sign/scale sensitivity and guard obligations only; no
   full physical-law identifiability claim.
6. Memory solved counts identical to empty (splits saturate); benefit is verification-cost
   reduction only.
7. Pre-existing pytest failures exist (see baseline log `../opencode_pytest_baseline.log`);
   they are unrelated to this investigation (torch shutdown access violation, import
   patterns). Recorded separately, not attributed to new code.

---

## 10. Reproduction

```powershell
# Two-thread wrapper (recommended)
.\opencode-research\scripts\run_opencode_research.ps1 -Stage confirm -Config opencode-research/configs/opencode_confirm.json
    -Frozen opencode-research/results/frozen_tasks_confirm.json

# Equivalent raw command
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
.\.venv\Scripts\python.exe -u -m blackstar.skills.experiments --stage confirm
```

- Checkpoints under ignored `runs/opencode/checkpoints/confirm/` (keyed by config +
  tasks SHA); compact results only under `opencode-research/results/confirm/`.
- Peak process-tree RSS 287.34 MiB (guard 2,560 MiB, abort 2,400 MiB); elapsed 445.38 s.
- Torch import causes a Windows access violation at interpreter shutdown; every
  invocation flushes output and ends with `os._exit(0)` (wrapped `pytest.main` for tests).

