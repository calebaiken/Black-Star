# Audit of Dynamics at 25f5976

GitHub main and v0.3-dynamics both resolved to `25f59765c1438da5c7d8ab6a025ea75d6e785f54`.
The local checkout was clean. There were no open pull requests. Both
[main](https://github.com/calebaiken/Black-Star/actions/runs/50353770735) and
[Dynamics](https://github.com/calebaiken/Black-Star/actions/runs/50255683705)
passed hosted CI. No additional merge was necessary.

## Recheck

The baseline passed editable installation, pip check, all 107 tests and both
Ruff checks. A new small run exercised the CLI, resume, inspection, evaluation,
prediction and local verification. All 30 original last-checkpoint hashes matched
the manifest and the 30 best checkpoints were present.

The [audit program](examples/audit_v03.py) compares new outputs with the archived
records, preserving the originals. To repeat, choose a **new** directory.

```powershell
python -m pip install -e ".[dev,research]"
python -m examples.audit_v03 runs/recheck-v03 --rerun
```

Remove `--rerun` to check an existing replica. The [result](results/v04/audit_v03.json)
records SHA-256s of historical inputs. Linux x86-64, Python 3.12.14, torch 2.16.0+cpu,
SymPy 1.14, NumPy 2.5.5, SciPy 1.17.0. With the original generator and CLI, the
following data agreed exactly after excluding times, throughput, local paths and
checkpoint bytes containing timestamps or timings.

| Archived measurement | Extent |
| --- | --- |
| partitions | All 170 rows, ordered fingerprint, canonical targets and split counts |
| transfer | 30 fresh 300-update runs, three seeds 7–9, all split scores and controls, token and exposure counts, loss summaries, parameter counts and best steps. Reloaded 60 new checkpoints. |
| constraints | All seven settings × three seeds, including the three recorded gradient samples per fit |
| models | 12 fresh 100-update fits, seed 7, parameter counts, initial and final errors and quadratic form |
| physics | 15 cases at 100 steps, seed 7, including interpolation, extrapolation, diagnostics, refinement and double-pendulum sensitivity |

These are same-code reruns. Separately, a NumPy implementation of the mechanical
right-hand sides and SciPy adaptive DOP853 used all 40 initial conditions per
system, 33 output times and tolerances (rtol, atol) of (1e−10,1e−12) and
(1e−12,1e−14). The double pendulum used a mass matrix solve. Maximum change
on tightening was below 2.3e−10. The largest discrepancy against the original
references was 3.805e−8 on Duffing, followed by 1.905e−8 on the double pendulum.
These checks test implementations given the same physical assumptions.

## Interpretation and remaining risks

* Recounting v0.2 again gave 78 of 78 familiar holdout answers in training.
  The v0.3 target sets are disjoint, but they reuse expression templates.
  Derivation conditions supervise about three times as many tokens. The early-bin
  loss is a proxy for forgetting, with a different expected delimiter for derivations.
* The v0.3 constraint study sampled only three gradient diagnostics. It can miss
  conflicts between those samples. The neural physical comparisons are narrow,
  single-seed fits, and stationary phase alignment removes the only dependence
  on the chosen constant potential.
* No discrepancies in the rerun score tables were detected. A verifier audit found
  unsupported nested cancellation, no full solution-set checks, a TypeError on
  non-text candidates, inconsistent treatment of nested and top-level zero
  division and a numerical resolution check that abstains even on large errors
  when tolerance is below machine epsilon. These issues motivate separate v3
  contracts. Earlier semantics remain available for historical reproduction.
