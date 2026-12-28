# Black Star development report

## Physics-guided JEPA · research branch

[Full report](JEPA_REPORT.md) · [Per-seed comparisons](results/jepa/CONFIRMATION.md) ·
[Architecture](JEPA_ARCHITECTURE.md) · [Reproduction](JEPA_REPRODUCTION.md)

The branch `research/jepa-auxiliary` descends from PR #6 at
`7aefd982e76810c376974347f34254e2fd495bd7`. Its optional predictive
loss uses existing physical and mathematical activations without a
new physics engine. The first six stages comprise 558 CPU fits,
167,400 optimizer updates and 1,386 checkpoint snapshots. The
[parent replay](results/jepa/baseline/strict_replay.json) is separate.

The joint loss showed no consistent advantage over the original fit,
an equally sized observation head, a detached predictor and shuffled
targets. Fixed harmonic drift worsened by 0.352 radians. A model with an
invariant input preserved true energy to about 10⁻¹⁴ yet drifted by
18.11 radians. Giving the tree reader ten joint examples changed both
arms from 0% to 100% on four masked structures. We retain the original
deployment and disabled training default. These are limited negative
findings on synthetic tasks and carry no release or deployment claim.

The sections below describe earlier work at its original review bases.

## Geometric and compositional intelligence · research branch

**A supplied structure made learning easier on some shifts. Its
limitations were visible on others.** A parsed tree gave 100% joint
accuracy on new layouts of familiar derivative rules and 0% when two
learned choices had to be combined. For large Duffing orbits, two
learned coefficients in the correct physical basis outperformed all
larger learned potentials. On the new graph law a symmetry-preserving
model still predicted repulsion where the true law was attractive.

[All results and negative findings](COMPOSITION_REPORT.md) ·
[Preregistration](COMPOSITION_PROTOCOL.md) ·
[Architecture and derivations](COMPOSITION_ARCHITECTURE.md) ·
[Model cards](MODEL_CARDS.md) · [Dataset cards](DATASET_CARDS.md) ·
[Reproduce on CPU](COMPOSITION_REPRODUCTION.md) ·
[Evidence and checksums](results/composition/README.md) ·
[Next tests](ROADMAP.md)

### Branch history and review order

`research/geometric-compositional-intelligence` starts at
`096953f7919a5e28cdff254b69debf24798eb3a1`, the audited
[geometric research tip](https://github.com/calebaiken/Black-Star/pull/5).
It inherits [SENTINEL v3](https://github.com/calebaiken/Black-Star/pull/1),
[transfer](https://github.com/calebaiken/Black-Star/pull/2),
[Academy II](https://github.com/calebaiken/Black-Star/pull/3) and
[the operand follow-up](https://github.com/calebaiken/Black-Star/pull/4).
The [baseline record](results/composition/baseline.json) lists the
original seven heads, five PRs, runtime and checks. The 629 baseline
tests passed. Existing results and configurations retained their
checksums, including 179 tracked files. Version 0.5.0, historical
checkpoints, NEXUS routes and the external integration boundary remain
unchanged. This branch carries no release or deployment instruction.

Start with the paired differences in
[the overview](results/composition/overview/contrasts.csv). Then read
the protocol alongside the design and scoring code. The commit links
below identify what was fixed before the first fits or deterministic
comparisons, and where the results first appeared. The complete hashes
are under `experiments.composition-1.studies` in
[project state](PROJECT_STATE.json). The original training stages
were both locked before inference for their study. C froze starts and
reference arrays before comparing deterministic methods.

Run `python -S -m examples.audit_composition_commits` in a full Git
checkout to check the publication sequence. It verified the original
179 files, all 54 design files, and all 84 first score files across the
six studies. This checks published history. It cannot prove blinding
or the time of private local computations.

| Study | Design | Protocol | Scoring | Pilot lock | Confirmation lock | Pilot data | Confirmation data |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A · algebra | [0e2e713](https://github.com/calebaiken/Black-Star/commit/0e2e7137075abc7d3af5543236473c083223f842) | [06ac9fa](https://github.com/calebaiken/Black-Star/commit/06ac9faefe22ad54e9cefd59c18087b680217c11) | [fabad4b](https://github.com/calebaiken/Black-Star/commit/fabad4b7bc204429974fa9926c1f4ab3409b0736) | [eb04bb5](https://github.com/calebaiken/Black-Star/commit/eb04bb5b70384cd88bbc4aeb7efd188ffc3645e4) | [0d762a1](https://github.com/calebaiken/Black-Star/commit/0d762a11fd8f598834945ae67d220cf73a2c7898) | [bf79693](https://github.com/calebaiken/Black-Star/commit/bf796931cb766794927c6683bd7c6b86798d9d37) | [22a430b](https://github.com/calebaiken/Black-Star/commit/22a430bbfef4a5f36ed357281dd5230bdfe08815) |
| B · physics | [a74a979](https://github.com/calebaiken/Black-Star/commit/a74a97972cf7978e9382d456156409af1fa9475e) | [4710378](https://github.com/calebaiken/Black-Star/commit/47103781751de0e10c05970b297c7239bcca2d26) | [a6a0ab2](https://github.com/calebaiken/Black-Star/commit/a6a0ab2c482d6dd09d4e553009a876c1758885de) | [d7f2926](https://github.com/calebaiken/Black-Star/commit/d7f29261ed5180bb4ed6d4b404032238bd79691f) | [6a28bc1](https://github.com/calebaiken/Black-Star/commit/6a28bc1e8474bb9b5c6cc52e7904c126b5c91aad) | [c3cd41b](https://github.com/calebaiken/Black-Star/commit/c3cd41b9cb9d98887700e638f2b8c1b8fc14b68f) | [d8ea243](https://github.com/calebaiken/Black-Star/commit/d8ea24325df508a31858c728cb65946c1b6ea206) |
| C · manifold | [76d0dcb](https://github.com/calebaiken/Black-Star/commit/76d0dcb3f9d8020b3b748eabf8188da5748f1f45) | [76d0dcb](https://github.com/calebaiken/Black-Star/commit/76d0dcb3f9d8020b3b748eabf8188da5748f1f45) | [76d0dcb](https://github.com/calebaiken/Black-Star/commit/76d0dcb3f9d8020b3b748eabf8188da5748f1f45) | — | — | [beee103](https://github.com/calebaiken/Black-Star/commit/beee103d489922cb1b323e060d051fa008f9d6e7) | [beee103](https://github.com/calebaiken/Black-Star/commit/beee103d489922cb1b323e060d051fa008f9d6e7) |
| D · proof | [d015286](https://github.com/calebaiken/Black-Star/commit/d015286e01429a6c8da3a11f75ba68a47c77b049) | [86ae3c6](https://github.com/calebaiken/Black-Star/commit/86ae3c66185ccc9b7e89815a8e44c0bb8a10abb6) | [86ae3c6](https://github.com/calebaiken/Black-Star/commit/86ae3c66185ccc9b7e89815a8e44c0bb8a10abb6) | [1b56046](https://github.com/calebaiken/Black-Star/commit/1b56046a63d4993f270fade1830969e5b1447661) | [2e5ff05](https://github.com/calebaiken/Black-Star/commit/2e5ff05a81a0f5b471f5fa19a16aaeb82ccdf845) | [be96fb0](https://github.com/calebaiken/Black-Star/commit/be96fb06469592e917f3153edd500cfe922655c4) | [02e6552](https://github.com/calebaiken/Black-Star/commit/02e65526cf7f62fcc2e7635e571813fc37483723) |
| E · locality | [20f3abf](https://github.com/calebaiken/Black-Star/commit/20f3abf0e20a087a1d15b7e8c723304cc62f9f43) | [20f3abf](https://github.com/calebaiken/Black-Star/commit/20f3abf0e20a087a1d15b7e8c723304cc62f9f43) | [20f3abf](https://github.com/calebaiken/Black-Star/commit/20f3abf0e20a087a1d15b7e8c723304cc62f9f43) | [09a1ac5](https://github.com/calebaiken/Black-Star/commit/09a1ac5f7549ab857f3c66544522bf3d83d750e8) | [3fbca05](https://github.com/calebaiken/Black-Star/commit/3fbca055bfd0b4b58abed86f4f225baddf2cadaf) | [ff7d0de](https://github.com/calebaiken/Black-Star/commit/ff7d0de9be9fdb81cec009002a02ff7fa9fbe149) | [59cc3b4](https://github.com/calebaiken/Black-Star/commit/59cc3b44a73e097692a2c1a94e45b4d2d85040a4) |
| F · restoring | [f0d243e](https://github.com/calebaiken/Black-Star/commit/f0d243e31b6d9357c786d84c753b1ee67b3f2ffc) | [f0d243e](https://github.com/calebaiken/Black-Star/commit/f0d243e31b6d9357c786d84c753b1ee67b3f2ffc) | [f0d243e](https://github.com/calebaiken/Black-Star/commit/f0d243e31b6d9357c786d84c753b1ee67b3f2ffc) | [c39764c](https://github.com/calebaiken/Black-Star/commit/c39764c951c264764c2f30aeee57bd405020e223) | [d09891e](https://github.com/calebaiken/Black-Star/commit/d09891ee62089ae5a5a374d3c67a40c5202e29e0) | [a2083c3](https://github.com/calebaiken/Black-Star/commit/a2083c31b66ff399d23349be8d4ee70174effa77) | [d57ab59](https://github.com/calebaiken/Black-Star/commit/d57ab59aaa16fddd90c88b618c002d38f404ecb6) |

### Results by scientific question

1. **Can operand binding and rule choice transfer separately?** Yes on
   this grammar. The tree found every operand but missed the inner
   shift on 240/240 new combinations. Constraining the masked logits
   lifted joint accuracy on familiar structures in new layouts from
   0% to 19.38%. On the smaller reader and decoder, strict order and
   shuffle both reached a floor after the matched practice block.
   Signed factorial training fixed the observed product failures but
   increased mean decrement error. Restricting the decrement inputs to
   degree and an intercept gave zero raw error on the held grid.
2. **Which dynamical biases helped?** Coercive tails preclude continuous
   escape under the stated autonomous assumptions. Force-fit state
   NRMSE on the large Duffing shift was 0.0274 for the supplied
   two-term basis, 0.5298 for the hybrid and 4.777 for the bounded
   network. Ten selected confirmation starts of bounded models have
   independent continuous escape certificates. The advantage of rollout
   over force fitting changed sign under equal force calls. A harmonic
   energy fit retained nearly exact energy with 5.81 radians of mean
   absolute cumulative phase drift. Potential gradients beat MessageGraph
   on held interaction exponent but lost badly on larger separations.
3. **What does projection discard?** At 32 steps, the projected sphere
   path had 0.1266 state NRMSE. Restoring the original speed reduced
   this to 0.00702. Exact free geodesic motion was at roundoff.
   This validates supplied geometry and local mechanics. Metric
   learning, general curvature, Lorentzian dynamics and GR remain open.
4. **Did learning improve proof search?** The policy and two deterministic
   heuristics each achieved 80% on the same 60 goals. All learned
   seeds exhausted the node budget on the same 12 chain problems.
   Every attempted step required rule provenance and a SENTINEL report.
   The policy ranks supplied legal edits.
5. **What explains the failed shift?** A separately registered test on
   fresh expressions raised joint recognition to 90% from 0% by
   supplying the power address. Removing surrounding context added
   no benefit. Both localized arms use an extra encoder pass. This
   experiment does not establish learned parsing or calculus.
6. **What explains the large graph errors?** On a second fresh population,
   clipping signed coefficients at inference reduced NRMSE from 10.59
   to 0.778 on identical weights. Training with a positive transform
   reached 0.309, behind MessageGraph at 0.207. The law is strictly
   attractive. The sign constraint would exclude a repulsive core.

### Execution, scope and checks

The five fitted studies ran sequentially on one CPU thread. Each used
three pilot and five paired confirmation seeds, disjoint stage data,
batch size 16, constant-rate AdamW and 300 updates per fit except 600
on primitive arithmetic. The deterministic geodesic comparison uses
three and five independent start blocks. Across the first experiments
there were 408 fits, 139,200 optimizer updates and 2,227,200 training
presentations. Peak recorded process memory was 462.2 MiB.
[Measured resources](results/composition/overview/resources.csv)
include stage-specific update, inference and analysis costs. The
[reproduction guide](COMPOSITION_REPRODUCTION.md) explains the timers.

A second pass from archived revisions matched all 1,061 weight
digests across 408 fits, including 102 deliberate restarts. The full
optimizer, RNG, validation history and raw output digests agreed.
635 checkpoint files were identical as bytes. Timing and interruption
metadata can differ. All 960 geodesic paths and their scientific
scores matched. These are same-stack repeatability checks.

The [local validation receipt](results/composition/validation.json)
records 823 passing tests in 125.67 seconds, Ruff lint and formatting
on 339 files, pip check, the frozen operator audit and the historical
CLI checks. The wheel was built with `SOURCE_DATE_EPOCH=1704067200`.
A rebuild from the reviewed source produced the same SHA-256 digest.
An install outside both the checkout and wheel source reproduced the
quick training evaluation, historical Small checkpoint response
and NEXUS verification output. An additional [strict wheel replay](results/composition/wheel_replay.json)
matched all six studies in one process in 22 minutes 25 seconds,
including deliberate restarts. Its measured peak of 623 MiB includes
earlier allocations in that process. Both timings and memory are
specific to this Linux CPU environment.

The separate review code uses exact arithmetic on mathematical
answers, independently assembles physical observables and checks
reduced scores, group counts, seed differences and intervals. The
raw audit covered 281,232 derivative responses including failures,
104,448 primitive predictions, 96,820 learned and control trajectories
excluding budget aliases, 960 manifold paths, 4,980 proof checks and
4,176 localized reader attempts. These are accounting totals across
methods and views. They are not independent sample sizes.

The initial manifold reference check failed before scoring. Both adaptive
tolerances were tightened with the same case and acceptance limit.
[The original values](results/composition/manifold/refinement.json)
are retained. Subsequent engineering checks added an explicit reference
domain and an undefined speed ratio at rest. No registered start has
zero speed. The committed reference data remain identical. The
comparison viewer and reporting tables were added after scoring and
do not select examples for a primary comparison.

The designs are synthetic and publicly committed. Model selection by
the released holdouts would invalidate fresh transfer claims. Whole
problem groups, related paths and shared physical systems limit
inference. Five seeds support only modest precision. These experiments
have no external replication, human benchmark, Windows runtime
measurement or deployed scientific client. The
[roadmap](ROADMAP.md) identifies next tests that distinguish locating
a subtree from using a supplied address, identifying a new force law
from extrapolating a given one, and improving search from imitating
the ranking heuristic.

---

## Earlier development report · Verification and Mathematical Transfer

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
