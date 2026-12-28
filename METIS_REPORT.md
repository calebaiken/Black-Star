# METIS · when does choosing a solver help?

**Keep METIS experimental.** Routing helped relative to the development-selected
fixed strategies on both confirmation sets. A depth-three decision tree achieved
higher observed success and lower CPU cost on both. The shifted clocks were
particularly favorable to a one-coefficient spring. They give weak evidence
for a general physical selection advantage.

[Registration](METIS_PROTOCOL.md) · [Architecture](METIS_ARCHITECTURE.md) ·
[Measurements](results/metis/README.md) · [Offline explorer](results/metis/qualification/confirmation/index.html) ·
[Replay](METIS_REPRODUCTION.md)

## What was tested

The local branch starts at discovery `551b129`. Commit `f0f99ac` records
the endpoints, populations and resource caps. `be6d7dd` precedes the census,
`ba7740f` precedes router fits, and the statistical implementation was locked
by `3c7798a` before confirmation. Earlier generator checks caught unsupported
powers and oversized trees before scoring. The final generator verified
witnesses of 6–9 steps on the 48 new proofs. All 32 archived easy composite
edit cases still passed. Their 106 original steps reverified.

The first smoke development set had zero proof headroom. The two-seed pilot
averaged 90% proof success against 70% fixed and 57.5% clock acceptance against
65% fixed. The larger five-seed development comparison was 85.63% versus
71.88% and 65.63% versus 68.75%, respectively. These are linked development
subsets. They add no independent confirmation groups. Neither task was
discarded. The primary policy stayed at λ = 0, temperature 1, no abstention.

## H1–H3 and H5 · paired confirmation

| Endpoint | Ordered proofs | Clock forecasts |
|---|---:|---:|
| Development winner | Step ranker, tied with bag | Sparse support SVD |
| Development union minus winner | 28.13 pp | 18.75 pp |
| Confirmation groups | 8 motifs × 6 | 48 initial states |
| Confirmation fixed | 23/48 (47.92%) | 24/48 (50.00%) |
| METIS, five-seed mean | 67.50% | 77.92% |
| Paired gain, 95% interval | +19.58 pp [3.75, 39.17] | +27.92 pp [16.25, 40.00] |
| One-sided sign randomization p | .03125 | .000060 |
| Holm adjusted p | .03125 | .000120 |
| Empirical union | 45/48 (93.75%) | 48/48 (100%) |
| Headroom above fixed | 45.83 pp | 50.00 pp |
| Oracle regret | 26.25 pp | 22.08 pp |
| Fraction recovered | 42.73% | 55.83% |

The union is unattainable without outcome information. For each input, use the
maximum binary success over measured actions, then average. Compute headroom
against the **development** winner. Gains and regret use actual end-to-end
grades. Only positive headroom defines the recovery fraction. Successful proof
claims required independent checking. A clock pass means all preregistered
numerical tolerances held, with no symbolic claim.

Both registered H3 tests pass conditional on their sign-exchangeability
assumption. Seed means were formed before group resampling. There were 162 and
187 positive decisions out of 240 per domain, with the same 48 problems
repeated for each seed. Proof gains were positive in five motifs, tied in two
and slightly negative in one. Two of the eight supplied about 79% of the net
gain. Bootstrap intervals with eight groups are coarse. The clock intervals
describe variation across initial states under two chosen mechanisms. They
cannot estimate uncertainty over a population of unknown laws.

![Confirmation policies](results/metis/qualification/confirmation/policies.svg)

| Policy, success in percent | Proof | Clock |
|---|---:|---:|
| Uniform | 26.67 | 44.17 |
| Cheapest development strategy | 2.08 | 14.58 |
| Handwritten | 62.50 | 75.00 |
| Five nearest neighbors | 62.50 | 54.17 |
| Logistic | 67.92 | 66.67 |
| Depth-three tree | **72.92** | **85.42** |
| Small MLP | 57.50 | 68.75 |
| METIS | 67.50 | 77.92 |
| METIS, λ = .25 | 67.08 | 77.92 |
| METIS, λ = 1 | 64.17 | 76.67 |

Against hand routing the gains were +5.00 pp [−22.51, 37.92] and +2.92
[−3.75, 10.42]. Against the tree they were −5.42 [−33.33, 19.58] and
−7.50 [−19.58, 4.58]. These descriptive intervals include both signs. There
is no demonstrated advantage over the strongest simple selectors. The hand
rule uses overlap on shrinking trees and edit otherwise, or a linear spring
when tanh of mean absolute second force difference exceeds .15 and sparse
otherwise. The tree and nearest-neighbor rules see the same 24 observables.

**Hindsight check.** The best proof strategies on confirmation, edit and
bag, each solved 24. Bag had four exclusive solves, value three, rank two and
edit one. The linear spring passed **47 clocks** after passing just 17 of 32
on development. Relative to that hindsight choice, only 2.08 points of
clock headroom remained. Its four exclusive successes and the direct model's
one explain why the union reached 100%. This is an important distribution
shift. Substituting the hindsight winner into H3 would change the registered
question.

## What did the network predict?

All-action Brier improved against per-action training frequencies from .1734
to .1549 on proofs and .2556 to .2367 on clocks. These are descriptive H2
results. Near-certain failures such as breadth under this tight cap simplify
the proof average. Shuffling measured rows reduced success to 46.67% and
60.83%. Constant inputs gave 45.83% and 50%. Observable structure matters,
though a simpler feature set sufficed for some tasks.

| Intervention, percent | Proof | Clock |
|---|---:|---:|
| Six raw statistics | 70.42 | 62.50 |
| No action information | 2.08 | 50.00 |
| No explicit product | 60.00 | 67.08 |
| No cost loss | 68.33 | 77.92 |
| Method descriptors | 54.17 | 81.67 |
| Hold out one method, IDs | 66.25 | 73.33 |
| Hold out one method, descriptors | 56.25 | 79.58 |

No action information collapses to the first eligible action on a tie.
Withheld-action Brier for beam_bag was .1662 with IDs and .1570 with
descriptors. For ridge it was .4040 and .3633. These two hand-coded examples
do not establish generalization to arbitrary solvers. The intervention
comparisons use paired outcome lookup after selection. They have no measured
deployment speed claim.

METIS chose rank 92 times, edit 58, overlap 48 and value 42. All 78 proof
failures exhausted nodes. For clocks, 129 decisions chose linear, 108 sparse,
two ridge and one full. At zero force noise the linear fraction was 10/45,
rising to 56/65 at SD .18. Noise labels were used only for this post hoc
breakdown. The behavior is consistent with detecting variation in the
prefix and favoring a simpler fit when estimates become noisy. It gives no
direct evidence of recovering a governing law or understanding a proof.

### Physical validity

| Confirmation median | Sparse | METIS | Hand |
|---|---:|---:|---:|
| Relative state error | .0608 | .0242 | .0224 |
| Relative force error | .0916 | .0529 | .0493 |
| Max phase error, radians | .0518 | .0378 | .0266 |
| Relative work defect | .1466 | .0401 | .0397 |
| Stable fraction | 1 | 1 | 1 |

Of 53 METIS failures, 30 failed only work balance. On quintic and saturating
cases the selector passed 70.00% and 85.83% versus 37.50% and 62.50% sparse.
The [refinement audit](results/metis/qualification/audit.json) changed no
grades in 288 evaluations at half step. Among 275 stable pairs the median
absolute change of relative state error was 9.79×10⁻⁸, maximum .000233.
An independent scalar RHS and adaptive RK45 check differed from the DOP853
reference by at most 2.06×10⁻¹⁰ in state components. These finite-horizon
checks leave long-run stability open. The earlier [clean in-family sparse
result](AUTONOMOUS_INTELLIGENCE_REPORT.md) stands. A harmonic test also
recovers force to relative error below 10⁻⁹.

## H4 · costs and amortization

| First measured CPU ms, including routing | Proof / attempt | Proof / pass | Clock / attempt | Clock / pass |
|---|---:|---:|---:|---:|
| Fixed | 51.67 | 107.83 | 8.33 | 16.66 |
| METIS | 46.23 | 68.49 | 7.94 | 10.19 |
| Hand | 30.91 | 49.45 | 7.86 | 10.48 |
| Tree | 32.17 | 44.12 | 7.41 | 8.68 |

The first METIS routing costs alone were 1.35 and .65 ms. Proof expansions
fell from 11.29 to 10.17. Mean checks **including replay** rose from 16.33
to 16.43 because more proofs reached the endpoint. Search alone used 11.29
and 10.17 calls. Each clock attempt had one grading event.

The exhaustive train/development/calibration census required 2,016 proof and
1,008 clock runs (112 + 32 + 24 inputs per domain), costing 49.16 and 7.17
CPU seconds. Training alone used 1,344 and 672 strategy labels. One primary
fit averaged .275 and .265 CPU seconds, excluding setup. The frozen specialists
cost an additional 1.06 and .86 seconds to fit. The confirmation census cost
17.05 and 2.19 seconds more. No confirmation labels entered fitting.

Dividing development census plus one fit by positive first-run CPU savings
gave 9,093 and 19,095 attempts to break even, excluding data construction
and already available specialists. **The clock estimate did not replicate.**
The [exploratory repeat](results/metis/qualification/timing.json.gz) timed
fixed, tree and METIS in random and reversed orders on each case and seed.
Proof saved 9.13 ms/attempt [2.52, 16.33], roughly 5,415 attempts to amortize.
Clock **spent** .40 ms more [.03, .87], leaving no finite break-even on that
measure. Per pass METIS still improved from 106.59 to 62.14 ms on proofs and
15.29 to 10.32 ms on clocks. H4's per-pass criterion held relative to fixed.
The tree cost 49.01 and 8.34 ms per pass. Local CPU timing is sensitive to
load, caches and case mix. No latency or energy guarantee follows.

## H6 · sharing and transfer

| Training condition, percent | Proof target | Clock target |
|---|---:|---:|
| C1 separate, 100 updates | 67.50 | 77.92 |
| Separate, 50 updates | 64.58 | 71.67 |
| C2 private adapters | 57.08 | 73.33 |
| C3 private heads | 60.42 | 72.08 |
| C4 balanced shared | 63.33 | 75.00 |
| C6 clock → proof or C5 proof → clock | 51.67 | 58.33 |
| C7 frozen encoder | 49.17 | 51.67 |
| C8 shifted labels | 51.67 | 65.42 |
| C8 unrelated task | 56.25 | 66.25 |

Balanced training lost 4.17 and 2.92 points versus separate training.
Its modest clock gain over 50 target updates used 50 extra source updates.
Pretraining lost 15.83 and 19.58 points versus 100 target updates and
also trailed the 50-update controls. After clock fine-tuning, proof development
success fell from 78.13% to 57.50% and Brier worsened from .143 to .232.
In reverse, clock success fell from 70.63% to 61.88% and Brier rose from
.198 to .275. This is evidence of interference on these fixed tasks. The
private variants have 6,802 and 5,668 parameters versus 5,602 shared. The
half-budget check measures update efficiency at fixed dataset size. It does
not measure a full sample-size learning curve.

## H7–H8 · confidence and auxiliary supervision

| Uncalibrated predictions | Brier | NLL | ECE | AUROC |
|---|---:|---:|---:|---:|
| Proof, all actions | .1549 | .4604 | .0715 | .808 |
| Proof, selected | .2197 | .6398 | .1097 | .618 |
| Clock, all actions | .2367 | .7291 | .1581 | .723 |
| Clock, selected | .1836 | .6010 | .1333 | .645 |

Selected confidence had weak discrimination and material calibration error.
Calibration chose T = 1 for all proof seeds and 1.5 for all clock seeds.
Selected clock Brier, NLL and ECE became .1737, .5306 and .0987. Calibration
does not change success-only ranking. The [per-action tables](results/metis/qualification/confirmation.json.gz)
include ten-bin reliability counts. All-action proof ECE rose from .0366
on development to .0715, and clock ECE from .0835 to .1581.

Development-median thresholds raised selective success to 77.78% on proofs
and 83.33% on clocks, but abstained on 77.50% and 32.50%. Overall success
fell to 17.50% and 56.25%. Accepting fewer cases is not evidence of a
guaranteed risk target. No epistemic uncertainty was estimated.

The JEPA clock arm reached 78.33%, observable and shuffled 77.08%, detached
and ordinary supervised 77.92%. The difference of one successful decision
in 240 gives +.42 pp [−1.67, 2.92]. No reliable latent-prediction advantage
emerged. Leave the auxiliary off, consistent with [earlier tests](JEPA_REPORT.md).

## C · exact reconstruction remains the control to beat

Across five new seeds on the **released** 32 cases per domain, exact
reconstruction and the nearest-validation selector each recovered 105/160
partitions and 120/160 invariants. The selector chose reconstruction every
time. A8 recovered 7 and 16, A4 recovered 12 and 14, uniform 2 and 5,
shortest zero. Each exact stream emitted one proposal on these cases,
with 135 and 140 verifier calls after eligibility checks, taking .048 and
.219 total CPU seconds. A8 emitted and checked 2,560 per domain, taking
1.835 and 1.295 seconds. All verified emissions recovered the planted class.
No functionally independent alternative to the planted integral was found.
The [supplement](results/metis/qualification/supplement.json) includes generation
cost and distinct counts. These are rediscoveries and leave the original
[panel findings](CONJECTURE_PANEL_REPORT.md) unchanged.

## Decision

Retain the census, verifier boundaries and compact controls. Prefer a tree or
even a single robust classical solver where supported by fresh development
evidence. Keep the neural architecture as a research comparator. NEXUS
integration would need prospective gains over a validation-selected *router*
including trees and robust classical fits, fresh independently generated
families, calibrated risk at useful coverage, repeatable net cost savings
and unchanged verification guarantees. If simple statistics continue to
match or beat the interaction model on larger panels, drop the product and
auxiliary heads or use the tree. There is no evidence here for a universal
scientific decision model.
