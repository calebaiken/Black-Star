# Registered five-seed conjecture benchmark

This study asks whether learning helps select a verifiable partition identity or polynomial first integral within a fixed search budget. Its reference branch starts at `6bc8c5e` on draft PR #9. The earlier three-seed study and its Linux replay have separate records. The new benchmark uses a different grammar, target distribution and accounting unit. Direct changes in accuracy between these studies do not estimate a treatment effect.

## Datasets and information flow

Each domain has 24 training parents, four validation parents and four parents in each of S0–S7. Each held-out parent appears at all five seeds. The constructor draws in a fixed order and retains the first examples satisfying the partition definition and disjointness audit. Static commitment covers training, validation and seven evaluation strata. S6 is drawn only after all primary and diagnostic weights, preprocessing, budgets and code have been sealed. A fresh draw uses a preregistered public seed. This is a chronological freeze in an open repository. The released panel is available for regression testing. A future independent generalization claim requires new data.

| Split | Partition identities (A) | Continuous planar dynamics (B) |
|---|---|---|
| S0 | Familiar two-size or capped-size instances | Familiar separable or one-interaction templates |
| S1 | A free part of size 24, withheld in training free pairs | Withheld speed parameter 7 |
| S2 | Three free sizes within the free family | Repeated pure axis in the separable family |
| S3 | Two capped colors | Mixed monomials only |
| S4 | One free color composed with a capped color | Two pure axes and one mixed term |
| S5 | Four free colors | Four monomials |
| S6 | Fresh free-plus-capped compositions | Fresh two-axis-plus-mixed compositions |
| S7 | A late multiplicity cap aliases an unrestricted prefix | A polynomial whose gradient vanishes on the observation grid perturbs a planted invariant |

S4 checks that each unsigned primitive occurred in training and the composition template did not. S5 retains targets exceeding the three-atom grammar. A construction can change several properties, such as support length and family. No effect is attributed to one of these changes in isolation.

| Stage | A | B |
|---|---|---|
| Supplied mathematics | Finite colored partition restrictions, formal series, 12 even factor sizes | Ten fixed bivariate monomials, continuous polynomial vector fields, Hamiltonian planting recipe |
| User-visible input to inference | Exact coefficients of degrees 0 through 24 | Fixed ordered grid with exact x, y, dx/dt, dy/dt |
| Training supervision | Observation paired with a canonical signed factor program | Observation paired with a canonical planted polynomial program |
| Learned decisions | Length, signed actions, context and expression features, plausibility scores | Same heads over domain-specific actions |
| Symbolic reconstruction | A0 recovers Euler exponents from the available prefix. A9 checks predicted support against exponent reconstruction. | A0 solves the sampled Lie matrix nullspace. A9 restricts the solve to proposed support. |
| Filtering and verification | Grammar check, duplicate check, prefix then independent exact count through degree 64, followed by clearing denominators in the finite rational identity | Grammar check, duplicate check, observed Lie residual, off-grid rational probes, then exact polynomial Lie derivative. A Jacobian determinant tests generic functional independence. |
| Grader-only information | Restrictions, hidden coefficients, planted answer, witness, family, manifest and ancestry | Field coefficients, hidden probes, planted answer, witness, family, manifest and ancestry |

The scorer can use similarity to the training archive. It receives only a domain and an ordered observation at inference. The generator and verifier share the public action semantics. Field coefficients and restriction specifications stay in the grader. Count and clock measurements use identical verifier implementations. A9 has no extra measurement channels. There is no claim of formal proof or independent research novelty.

The manifest gives record IDs from generator version, split, domain, seed and draw index. Each row separately commits its exact system, parentage, support, target, observation, complexity, reachability and witness. N0 denotes exposed identities, including matches in the first study. N1 denotes new parameters or cases in familiar constructions. N2 denotes the registered withheld structure, composition, extrapolation or near-miss. A post-training planted recovery remains synthetic. N3 would require independent mathematical verification and external prior-art review. No generator assigns N3.

For A, expand each allowed part and cap into integer Euler exponents. The least differing exponent changes the corresponding formal coefficient. For B, expand polynomials over the rationals, collect terms, discard additive constants, divide by a nonzero leading coefficient and compare both variable permutations. Field fingerprints separately quotient coordinate renaming and constant time scaling. Targets, planted or decoy parents, equivalent systems and identical measurement tables cannot straddle splits. Matching measurements conservatively group examples and do not establish equivalence. More general changes of coordinates, nonlinear reparameterizations of first integrals and unknown historical publications are outside this audit. The generator records the shared root of transformations it performs.

The grader tests membership of the exact planted answer in the public bounded grammar, with affine normalization for B and fixed physical coordinates for proposals. A witness certifies reachability. A missing atom, unmatched coefficient magnitude or exceeded term bound certifies exclusion. Unsupported targets yield unknown. A different valid invariant can still count as a discovery even if the plant is unreachable. Full denominators always include all three categories.

## Models, budgets and endpoints

The primary panel runs A0 exact reconstruction, A1 randomly initialized ranking, A2 cyclically shuffled targets, A3 symbolic tokens only, A4 numerical features only, A5 joint, A6 joint with alignment, A7 joint with stopped-target prediction, A8 both objectives, A9 learned support with exact coefficient reconstruction and A10 learned stochastic grammar construction. Uniformly shuffled and shortest-first enumeration supply two additional controls. A1–A8 rank the full public grammar. A10 samples a length, support without replacement, and signs, and charges repeat completions. Deterministic reconstruction failures are charged when submitted. A symbolic solver may exhaust its stream before its cap.

A3 embeds position-tagged digits in the observable table and ordered candidate tokens. A4 uses the fixed numerical encoding with action and length heads. The joint models combine the two views of the same measurements. Auxiliaries use a per-coordinate variance floor. Fits share initialization and batch schedules at each applicable seed. All trained arms use 24 updates of eight cases. Both total and gradient-receiving parameter counts are recorded. A9 and A10 use the frozen A8 tensors. Seven one-factor comparisons run on validation against A8, covering complexity cost, training-archive redundancy, hard negatives, input canonicalization, observation count, width and grammar size. The unordered view permutes commutative action order while the auditor and independent verifier keep canonical semantics.

Development profiling used only validation queries and training seed 911. The committed budget rule selected K of 1, 4 and 16 and 25 ms of end-to-end wall time on one logical CPU. The primary endpoint is family-weighted Discovery@16 on S2–S4 in each domain. For K, a complete emitted attempt occupies a slot before validation, deduplication or verification. Thus at most K raw proposals and K calls receive credit. Pool scores are separately counted and timed. For clock trials, elapsed time includes observation preprocessing, generation, reconstruction and verification. A late emission or grade is charged and earns zero credit. Cooperative cancellation can overrun. Fresh worker setup and model loading are recorded separately. Isolated worker peaks measure process resident memory including the interpreter and libraries.

Discovery@K uses all instances; conditional discovery uses reachable instances. Candidate precision uses all raw proposals. Calibration, confidence coverage, Brier score, ten-bin ECE and false discovery rate at confidence 0.5 use independently graded candidates carrying a score. Controls without scores have empty calibration entries. Verification and timeouts have separate denominators. Restricted first rank assigns 17 for failure at K=16. Clock failures remain in time-to-discovery analyses with censoring and a horizon-capped time. Kaplan–Meier medians may be unestimable. A counts prefix compatibility, independent screening and exact rediscovery of the supplied finite-product identity family. B counts exact conservation, maximal generically independent submissions within a query, functional independence from the plant, and affine planted recovery.

Five seeds evaluate the same parents. Report per-family/per-seed results, mean and median, paired differences, and 999 family/parent bootstrap replicates with common resampled seeds. Directional family sign tests use Holm correction across all confirmatory contrasts. Three structural families per domain allow a smallest possible one-sided sign-test p of 0.125. Even unanimous effects cannot satisfy the confirmatory threshold here. H2 separately tests the registered per-seed descriptive threshold. H7 is deferred. Report training amortization against A0, separating setup, fitting, inference and verification. The committed registration contains the decision rules and planning limits.

## Replay

Use the CPU environment from [the lab guide](CONJECTURE_LAB.md). Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. From the repository root run the following commands in sequence. Use a new output directory for each replay. The commands work in PowerShell and Bash.

```text
python -m blackstar.conjecture.panel_run fit runs/panel-v2-replay
python -m blackstar.conjecture.panel_run challenge runs/panel-v2-replay
python -m blackstar.conjecture.panel_run evaluate runs/panel-v2-replay
python -m blackstar.conjecture.panel_run report runs/panel-v2-replay
```

The default design is the committed registration. To investigate the construction and calibration separately, run `python -m blackstar.conjecture.panel_run prepare runs/panel-dev-design`. Measured development timings can select a different clock on another machine. Reuse the committed design for comparison. Torch file hashes protect each local run; tensor digests allow cross-run comparisons. Count-limited results can be compared case by case. Elapsed trials and process peaks depend on the host.

[Machine-readable registration](results/conjecture/panels_v2/registration.json) · [Static manifest](results/conjecture/panels_v2/static.json.gz) · [Development timings](results/conjecture/panels_v2/profile.json)
