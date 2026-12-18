# Black Star development report

**The strongest positive result is narrow.** A learned tagger and separately
supervised arithmetic module solved 166 of 180 trials at unseen polynomial
degrees. The same pipeline solved zero trials on the renamed-variable shift.
The direct decoders solved zero on the degree shift. The evidence supports
transfer of some supervised operations in a familiar representation. General
mathematical reasoning remains unestablished.

[Verification review](https://github.com/calebaiken/Black-Star/pull/1) ·
[Mathematical Transfer review](https://github.com/calebaiken/Black-Star/pull/2) ·
[Run on CPU](REPRODUCIBILITY.md) · [Machine-readable state](PROJECT_STATE.json)

## 1. Repository continuity

Initial inspection found a clean tree, no open pull requests and identical
`main` and `v0.3-dynamics` at
`25f59765c1438da5c7d8ab6a025ea75d6e785f54`. This superseded the older
handoff. No Dynamics merge was needed. Created `v0.4-verification` from
that baseline and based `v0.5-mathematical-transfer` on Verification.
Both proposed changes remain subject to review. All ten pre-existing
measurement files, historical training presets and checkpoints were retained.

## 2. Dynamics audit

The baseline passed editable installation, dependency checking, both Ruff
checks and 107 tests. A fresh short training run exercised save, restart,
inspection, evaluation, prediction and the local request interface. The
30 historical last-checkpoint hashes matched. The 30 historical best files
were present. The [audit](AUDIT_V03.md) distinguishes checks of those
files from reloads of all 60 newly generated checkpoints.

## 3. Results recovered

The [five Dynamics records](results/v04/audit_v03.json) agreed with fresh
same-code calculations after separating time, throughput, paths and
serialization. The recheck included the 170-row partition, 30 language
fits, 21 constraint fits, 12 short physical fits and 15 physics cases.
Checks included seeds, budget, parameter counts, split scores, gradient
samples and controls. Independent NumPy equations plus adaptive DOP853
tested the seven mechanical references at 40 starts and 33 times each.
The largest difference was 3.805×10⁻⁸ on Duffing. Tightening tolerances
changed any checked coordinate by less than 2.3×10⁻¹⁰.

## 4. Discrepancies and qualifications

* The archived v0.2 familiar-format split repeated all 78 distinct answers
  from training. Dynamics separated answer strings but reused templates.
  Some older derivation conditions supervised roughly three times as many
  tokens. Sparse gradient samples could miss conflict between observations.
* The historical verifier had limited domain and solution-set handling.
  New off-suite cases found additional v3 errors involving dependencies,
  substitutions, lost poles, boundary expressions, spurious constants,
  vanishing differential operators and numerical precision. The
  [repair history](VERIFICATION.md) preserves the original scores.
* The first exploratory transfer probe generator had 48 wrong variable
  names in answers. An independent differentiation check caught them
  before scoring. Both commitments remain, with the correction at
  `98d0dc0`. Separately `481d534` removed inapplicable rounded metrics
  from derived summaries. No primary predictions changed.

## 5. Verification, architectures and provenance

SENTINEL v3 checks bounded algebra and calculus, connected steps,
conditional identities, the direction of implications and complete finite
solution lists. It retains domains, denominators, assumptions, dependencies,
units, evidence and proof obligations. Physical checks cover conversions,
natural-unit exponents, differential conditions, applicability of signed
balances, normalization, parity and numerical resolution. Unsupported input
can lead to abstention. External JSON checks use an allowlisted parser and
a bounded subprocess. Free-text justifications are recorded as supplied.

| Frozen set | Valid accepted | Invalid rejected | Abstentions including unknowns | Coverage of labeled cases |
| --- | ---: | ---: | ---: | ---: |
| Development | 186/186 | 180/186 | 18/384 | 98.39% |
| First held-out | 744/744 | 720/744 | 72/1,536 | 98.39% |
| Structural stress test | 445/512 | 445/512 | 198/1,088 | 86.91% |

Observed false acceptances and false rejections were zero in these samples.
Selective accuracy was 100% among decisions. On the first held-out set,
the legacy adapter covered 22.58% of labeled cases. The measured v3 cost
was 3.976 seconds versus 0.851 seconds for that adapter. All first
[operation, difficulty and corruption tables](results/v04/verification_blind.json)
remain available. These deterministic rates have no probability interpretation
for a new claim. Instance keys were withheld within this project. Templates
were known and there was no external adjudicator.

A subsequent exhaustive [integer oracle](examples/audit_integer_sets.py)
matched 7,317 classifications and exposed 141 abstentions on factored roots.
All 7,458 now agree on the same finite grid. This is post-repair evidence.

[Model cards](MODEL_CARDS.md) separate learned extraction, NMU/NAU, gated
NALU, MLP, supplied arithmetic, the product-feature control and symbolic
differentiation. Local [NEXUS v2](blackstar/schemas.py) versions the twelve
scientific contracts and distinguishes symbolic, classical, trained,
untrained and experimental capabilities. A paired request identifies both
checkpoints, each candidate and its verification evidence. For
`diff 54*x**13+3` the direct answer `326*x**2` failed. The learned
arithmetic route returned `702*x**12` and passed. No Polyloquy system
was modified.

## 6. Partitions and leakage

The [primary split](DATASET_CARDS.md) had 324 training, 36 validation
and 684 test prompts, with 36 per shift. All 1,044 prompts and targets
were unique under text and canonical comparisons. No commutative duplicate
or Dynamics target crossed into the new data. The primary set had 13 input
trees, 8 expanded structures, 14 templates, 6 derivation patterns and
6 families. Training and test shared one template, 64 coefficients, 9
exponents and 9 offsets. A separate 180 paired views repeated canonical
targets and were excluded from aggregate scores. The answer grader uses
bounded rational series arithmetic independent of source differentiation.
Five training seeds revisit the same problems.

## 7. Mathematical generalization

Trials below pool seeds 17–21. The 180 degree trials come from 36 prompts
at degrees 12–15. The full test has 3,420 trials. An abstention counts
against all-input accuracy. Full [per-seed tables](GENERALIZATION.md)
give variability, paired changes and exact-match counts.

| Selected route | Degree successes | All-test successes | Mean all-test accuracy |
| --- | ---: | ---: | ---: |
| A, original | 0 | 24 | 0.70% |
| B, rotary | 0 | 43 | 1.26% |
| C, scalar heads | 0 | 28 | 0.82% |
| D, extraction supervision | 0 | 56 | 1.64% |
| E, learned fields and exact arithmetic | 174 | 1,039 | 30.38% |
| F, exact parser and NMU/NAU | 172 | 1,765 | 51.61% |
| G, learned fields and NMU/NAU | 166 | 822 | 24.04% |
| H, explicit product | 180 | 2,520 | 73.68% |
| I, external symbolic solver | 180 | 3,420 | 100% |
| J, verified hybrid | 174 | 1,040 | 30.41% |

H supplied the product and solved all 504 supported monomials per seed.
I alone solved the 180 structural cases per seed. J accepted 56 direct,
770 learned arithmetic and 214 exact arithmetic proposals. The independent
grader agreed on all 1,040. It abstained 2,380 times. J added only one
successful trial over E. The agreement is specific to these inputs.

The paired diagnostics isolate a parsing failure. F and G used the same
arithmetic weights and solved all 180 trials on the original combinations.
After renaming the variable, F still solved all 180 with its exact parser.
G solved none. Reversing addition, reversing multiplication or rewriting
the power produced the same split. Merely changing the additive constant
also hurt F, which solved 118/180, and G, which solved 125/180.

## 8. Parsing and arithmetic ablations

D recovered all four fields on 174/180 degree trials despite its failed
answer generation. Given exact fields, the MLP, NALU and NMU/NAU solved
10, 0 and 172 trials respectively. The latter recovered all 180 products.
Four of five additive units used the coefficient and offset to approximate
a decrement. A full-rank linear fit recovered the decrement on every new
arithmetic probe. This points to optimization and inductive-bias questions.

A [follow-up](results/v05/followup.json) used 480 views of 48 new problems.
The subsequent [width study](results/v05/width.json) crossed 24 draws with
72 views. Primary joint extraction rose from 0/120 to 15/120 when widths
were exchanged, then 120/120 when equal widths were included. Frozen
learned arithmetic solved only 24/120 of the last group. Hiding digits
collapsed the 24 primary prompts to one familiar template. The masked
reader trained on crossed widths parsed 100% on 12 familiar patterns and
10.67% on 60 unfamiliar patterns. Diversity and length also changed.

## 9. Curriculum and supervision

Eleven Small conditions used paired initializations, 648 updates of 18,
36 exposures per example and five seeds. Mean test equivalence was 0.85%
mixed, 0.32% progressive, 0.70% replay and 0.85% adaptive. Replay reduced
easy-example forgetting from 30.00 to 11.67 percentage points relative
to progressive training. Mean forgetting was 1.67 points for mixed training.
None solved an above-range degree trial.

Full derivation and intermediate supervision scored 1.75% and 1.40%.
At 94,176 supervised tokens, matching mixed training, these became 0.94%
and 0.67%. The matched derivation change was +0.09 ± 0.42 points.
Only two seeds in the full derivation condition reached 90% on the
36-row training probe, at steps 648 and 594. Filtering synthetic labels
and replacing failures with supplied clean targets scored 0.50% versus
0.32% for the noisy control. Training scores, censored learning curves,
time, gaps and paired differences appear in the [manifest](results/v05/training.json)
and [comparisons](results/v05/comparisons.json). Matching token counts
does not equalize information, answer masks or compute.

## 10. Physics-guided training

All 21 original constraint scores and sparse diagnostics repeated. Extending
to five seeds gave ramped RMSE 0.31415 versus data-only 0.31632, a paired
difference of −0.00216 ± 0.00863. This reverses the three-seed ordering
with a change smaller than its sample SD.

The [six-system study](DYNAMICS_GUIDANCE.md) compared 14 approaches,
5 seeds and 300 updates. The primary endpoint is state RMSE across 32
starts through 64 free steps. For harmonic, Duffing, damped, driven,
pendulum and gravity, the combined loss changed mean RMSE versus data by
+0.00156, +0.01291, +0.00047, +0.00054, +0.00121 and −0.03314 respectively.
Damping and drive contribute signed work. The balance-only objective
helped all five larger-orbit fits.

The restricted Lagrangian and symplectic models improved mean primary
errors in all six systems with additional kinematic knowledge. Both lost
to data-only at harmonic amplitude 2. Known-equation RK4 was much more
accurate. At harmonic amplitude 1.25, the angular term accounted for
99.4% of data-only state MSE. Better amplitude under the energy penalty
was outweighed by higher angular error. The Hamiltonian model had learned
energy drift 2.18×10⁻⁷ but true energy error 0.00959 and state RMSE
0.36194. Its internal conservation did not establish physical accuracy.

## 11. Gradient conflict

The [cosine histories](results/v05/gradient_cosines.json.gz) cover 300
updates in all 455 new and repeated mechanical fits. The analysis uses
210 matched changes for the seven auxiliary objectives on six systems.
The fraction of conflicting gradients over the first 100 updates correlated
−0.044 with log relative error across the pooled sample. Leaving one system
out, a linear rule predicted the sign correctly 60.00% of the time versus
68.10% for a constant rule. Using all updates gave 58.10%. Shared controls
and only six systems limit inference. The [analysis](results/v05/guidance_comparisons.json)
does not identify conflict as a cause.

## 12. Numerical references, calibration and pilots

* Tightening DOP853 tolerances changed a rollout coordinate by at most
  1.42×10⁻⁸ through dimensionless time 19.2. Maximum sampled training-label
  difference was 1.69×10⁻⁷. Centered differences reached orders 1.990–2.000
  across four real fields. At 128 intervals their spectral counterparts
  agreed with closed forms within 5.2×10⁻¹⁴ RMSE.
* On 16 double pendula an initial angular perturbation of 10⁻⁷ rad led
  to 0.1-rad RMS separation after 31.72 time units on average. The
  [benchmark report](BENCHMARKS.md) separates censored horizons and late
  statistics. It also reports quantum mass, phase-sensitive state error,
  phase-invariant fidelity, energy and PDE residual separately.
* Each field operator used 384 fitting functions, 127 calibration functions
  and 64 clean test functions. A 90% simultaneous one-step Fourier band on
  64 grid points covered 61/64 heat and 59/64 Burgers functions, falling to
  0/64 for both on unseen frequencies. The combined PINN fit had mean
  position RMSE 0.0000128 inside [0,π] and 7.81 on [2π,4π].
* In the [pilots](results/v05/pilots.json) 12 bound Schwarzschild orbit
  integrations matched independent precession quadrature within 1.35×10⁻¹³
  rad at the tightest setting. For synthetic 2.2 μs decay timing, modeling
  8% background gave 0.06865 μs RMSE versus 0.28230 μs when ignored.
  Nominal 95% intervals covered 243/256 replicates. Pulse residuals flagged
  5/512 clean, 40/512 displaced and 509/512 overlapping synthetic traces.
  These tests use specified models and generated observations only.

## 13. Testing and continuous integration

The Verification branch passed 211 local tests and
[push](https://github.com/calebaiken/Black-Star/actions/runs/50378154059)
and [pull request](https://github.com/calebaiken/Black-Star/actions/runs/50378162373)
checks. The combined branch passed 315 local tests, including transfer,
physics, dataset integrity and project-state checks. The preceding 313-test
suite also passed with three CPU dispatch settings and six Python hash
seeds. See [current pull request checks](https://github.com/calebaiken/Black-Star/pull/2/checks).
The [CPU workflow](.github/workflows/cpu.yml) installs the editable package,
checks dependencies, lint and formatting, runs pytest, reports failed
test names, reloads a short fit, calls an isolated verifier and tests the
wheel outside the checkout. Full fitting sweeps run separately. An installed 0.5.0 wheel was also tested from outside
the checkout with both NEXUS versions, a restart, a benchmark and hybrid
inference from the extracted archive.

One [earlier push job](https://github.com/calebaiken/Black-Star/actions/runs/50379043372)
failed twice during pytest while the pull-request job on the same head
passed. Access to that run’s detailed log was denied. Its specific test
and cause remain unknown. The subsequent workflow adds failure annotations
and a separate wheel installation check. No test was disabled or
tolerance relaxed.

A [later failure](https://github.com/calebaiken/Black-Star/actions/runs/50380225738)
on one runner identified a mismatch in the operator split commitment.
In `70baa96` we preserved the original numeric inputs and noise separately
for each split, retained the exact original fingerprint tests, and added
an independent redraw diagnostic. The [additional local recheck](results/v05/operator_recheck.json)
matched 20/20 checkpoint files and 180/180 prediction hashes. A common
cause for both historical jobs has not been established.

The [push job](https://github.com/calebaiken/Black-Star/actions/runs/50381322818)
at `60e86f6` measured 65 redrawn values differing by at most 1.11022×10⁻¹⁶.
The [pull request job](https://github.com/calebaiken/Black-Star/actions/runs/50381329397)
found no differences. Both verified the stored inputs exactly and passed.

## 14. Resource use

Linux x86-64, Python 3.12.14 and PyTorch 2.16.0+cpu. Each study process
used one training thread. Summed elapsed times of profiled jobs were
2,786.6 seconds for first runs and 2,719.4 for the fresh repeat. CPU time
was 2,771.7 and 2,668.8 seconds respectively. Some jobs overlapped.
Peak observed process RSS was 442 MiB. These exclude installation,
the historical audit, CI, development and separate aggregation. Allow
about 1 GiB per full study plus the environment. No new accelerator or
paid infrastructure was provisioned. Windows and GPU performance remain
unmeasured. Genesis and Proto retain their original forward-only status.

## 15. Checkpoints, manifests and reruns

[Reproduction commands and checksums](REPRODUCIBILITY.md) identify the
private workspace archives and all paths under `runs/v05/`. The small demo
uses `paired/D_extract-17/last.pt` and `paired/nmu-17/last.pt`.
The complete archive adds the other paired, follow-up, width, guidance,
legacy, operator and PINN files, predictions and traces. We checked 790
checkpoint and 125 prediction file hashes after extraction. Keep large
artifacts outside Git. The main and verification branches require no
transfer weights.

The [full repeat](results/v05/complete_audit.json) agreed on all 16 records
after accounting for timing and serialization, 790 weight hashes and
335 prediction hashes. Of 790 checkpoint files, 640 matched byte for byte.
All 150 differing restart states matched after removing timing and
throughput. Counts of fits are 90 primary, 35 exploratory, 25 width,
420 mechanical, 35 historical-setting, 20 field operator and 15 trajectory
fits. This is same-code reproducibility on one machine. Independent
numerical checks address selected mathematical and physical references.

## 16. Scientific limits

The observed failures constrain the claims. Memorization, correct syntax,
in-domain calibration, verified outputs and internal invariants can each
coexist with substantial errors elsewhere. Restricted parsing, resource
bounds and a limited set of transformations prevent a general proof claim.
An unsupported expression has no negative truth label. The five seeds
measure training variation. They do not account for the choice of systems,
architectures, labels or task distribution. The [bibliography](REFERENCES.md)
identifies primary methods and sources used. The arXiv PDF host was
unavailable, so original authors’ source and implementation materials
were used for the arithmetic architecture review.

## 17. Review and commit record

| Review or record | Git reference |
| --- | --- |
| [Verification #1](https://github.com/calebaiken/Black-Star/pull/1) into main | `a13f5966ed7528e06e2ae5a2569c9753bb89f576` |
| [Mathematical Transfer #2](https://github.com/calebaiken/Black-Star/pull/2) into Verification | `11d56ae` integrates Verification. `8c102c3` records the study and `70baa96` preserves the exact periodic inputs. |
| Baseline audit, primary freeze, scorer, first results | `983bc45`, `cceb668`, `5569028`, `dbc5fd0` |
| Structural lock, first scores, integer enumeration | `cc099c8`, `5c83f25`, `bcbed7f` |
| Transfer design, evaluation, checkpoint lock and first scores | `699065d`, `b215fc3`, `71629ef`, `f37be65` |
| Mechanical, numerical, operator and pilot results | `1cbb9c3`, `9133356`, `0e441d4`, `2f75fc3` |
| Hybrid provider, width lock, width results, full audit | `c44fe85`, `16d928e`, `ebb20e5`, `6b5a2cf` |

Review #1 before #2. Preserve review requirements when changing the second
base after integration. These are proposed branch changes, with no merge
to main, release tag or package publication.

## 18. Remaining objectives

General parsing, proof search, independent external verification, safe
routing across a broader science catalog and reliable uncertainty under
distribution shift are open. The [roadmap](ROADMAP.md) gives validation
criteria for all nine future physical applications. Relativistic,
timing and waveform work is limited to the pilots above.

## 19. Machine-readable project state

[PROJECT_STATE.json](PROJECT_STATE.json) retains the Dynamics and Verification
records and adds the exact transfer counts, protocol links, fit status, versions,
artifact fingerprints, repeat totals and unresolved questions. Tests check
file paths and summary counts against per-seed data.

## 20. Recommended next experiments

1. Preregister unseen anonymized syntax and expression families. Cross
   sign, variable and magnitude independently. Compare a constrained
   tagger, raw decoder and full-rank linear arithmetic diagnostic.
2. Obtain externally authored blinded verification claims. Measure
   decision errors, obligation completeness and abstention by difficulty,
   including previously unsupported structures and unit conventions.
3. Compare phase-aware multi-step training with data and energy baselines
   at matched cost. Test conflict prediction on new systems. Hold out
   frequency and noise regimes when validating calibrated field bands.
