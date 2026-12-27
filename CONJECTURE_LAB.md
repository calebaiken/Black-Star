# Black Star Conjecture Lab

This research module measures the cost of proposing a correct relationship from a bounded grammar. A verified rediscovery counts once per observation. The case record also says whether the recovered expression matches the construction used to create the data. See the [registration](CONJECTURE_PROTOCOL.md).

## What the two experiments ask

**A.** A partition restriction gives an interval of positive part sizes, allowed modular residues and a per-size multiplicity cap. Different restrictions are independent colors. The supplied counting algorithm produces exact coefficients through degree 12. A signed atom +j in a proposal means division by 1−qʲ, and −j means multiplication by that factor. For example, allowing at most two parts of size three gives 1+q³+q⁶. A successful proposal is (1−q⁹)/(1−q³). The verifier checks coefficient prefixes through degrees 12 and 36, then clears denominators and multiplies integer polynomials. All denominators have constant coefficient one, so the final equality holds as a formal power series to every order. Sample agreement alone cannot earn verification. The finite part alphabet excludes identities that require unrestricted infinite products.

**B.** A planar vector field supplies 16 exact (x,y,ẋ,ẏ) measurements on the fixed four-by-four grid. A signed atom denotes a monomial with unit coefficient. The basis in order is x², x³, x⁴, y², y³, y⁴, xy, x²y, xy² and x²y². The generator plants H by setting F=(1+x²+y²)(∂H/∂y,−∂H/∂x). This gives smooth nonlinear autonomous fields, including systems with state-dependent speed along the same level curves. Samples, states and time are dimensionless. A candidate succeeds if it is nonconstant and ∇H·F vanishes as a polynomial over the rationals. This certifies constancy along every classical solution for its interval of existence. Four integer probes and one rational probe precede the polynomial check. The experiment makes no assertion about numerical trajectory drift. A different first integral can be valid.

The symbolic control in A repeatedly reads the next residual coefficient and removes that Euler factor. The grammar's largest size is visible in the prefix. B constructs the sampled Lie-derivative matrix for the full supplied basis and performs pivoted row reduction. It rounds only unit-magnitude sparse vectors and submits them to the same exact grader. These controls expose the value of the supplied library and exact observations. Uniform and shortest-construction-first searches give two cheaper references. The latter orders equal-length candidates by the public enumeration.

## Representation and inference

The local scalar parser allowlists real variables and parameters, exact rational arithmetic, guarded division and bounded natural powers. It lowers a quotient to AXIOM polynomial trees and records all original nonzero obligations. The equality grader checks the intersection of those domains. Scalar structural IDs flatten and sort associative commutative sums and products. They preserve subtraction, exponent roles, bindings and denominator guards. An ID is a structural deduplication key. Exact mathematical equivalence has a separate grader. Ordered serialization and AXIOM occurrence counts remain available. The grammar uses one to three distinct signed atoms with a positive first atom. This fixes a scale convention for B and excludes reciprocal-only proposals for A. The grammar disallows zero and constant invariants, repeated factors and cancelling operations by construction.

Both domains train independently. The symbolic encoder reads the grammar's ordered signed terms bracketed by start and stop markers. For B each signed token identifies a whole basis monomial. Two attention layers use width 64, four heads, feed-forward width 96 and dropout 0.05. The numerical encoder takes an ordered table with up to 128 rows and four channels. It encodes sign, log(1+absolute magnitude)/8 and channel presence, then applies a 96-unit MLP to reach a 64-dimensional latent. The table can encode coefficients, polynomial samples, measured derivatives or trajectory coordinates. Neither experiment estimates derivatives by finite differences. Exact integers remain available independently of tensor conversion.

The GRU decoder learns signed term and stop probabilities with teacher forcing. A mask enforces increasing atom indices, the domain basis, first sign and maximum length. Ranking evaluates all 1,024 A candidates or 580 B candidates from the grammar. Construction expands only the current beam, emits completed programs and reranks those completions. The smoke runner can perturb expansion priorities by seeded Gumbel noise for stochastic proposals. In joint arms a learned cosine compatibility score multiplies the grammar likelihood by a sigmoid factor. Recorded confidence is this uncalibrated plausibility estimate. Verification consumes only the typed candidate and the reference system.

Training uses contrastive logistic terms for matching, mismatched and single-sign-mutated targets. Alignment uses mean squared distance between the observation and the compatible symbol code. Predictive training uses a separate MLP from the observed code to a detached encoding of the target expression. The symbolic encoder learns from supervised compatibility. A 0.25 per-channel standard-deviation floor on both codes regularizes auxiliary training. The same modules, seeded initial tensors and batches are present in all arms. The observation-only arm uses decoder likelihood, and the joint arm adds compatibility. Stored parameter counts include inactive modules. After fitting, the runner reports both encoders' effective ranks, variance, collapse indicators and within/between-family cosine similarities. Reversing the commuting terms and changing one signed term separately probe the symbolic codes. Predictions made from training-only targets and evaluation-only representation diagnostics never become inputs during proposal generation.

**Proposal score.** The five weights multiply log plausibility, negative cost, observation consistency, structural utility and distance to the nearest signed term set in training. A costs one per factor. B costs the nodes of the fully parsed polynomial. A utility favors distinct part scales and B utility rewards coverage of both coordinates. Consistency uses the supplied prefix or measured Lie residual only on the submitted shortlist. These are heuristics. The primary run fixes weights to (1, 0.02, 0, 0, 0). The development sensitivity panel uses (1, 0.02, 1, 0.1, 0.1) and removes each component in turn.

**Budget interpretation.** The count budget applies to distinct candidates whose mathematical evidence is evaluated. Constructing a prefix and computing a neural proposal score are search work. The receipt gives expansion count, pool size, number scored, shortlist size, consistency screens, verifier calls and elapsed time. When the entire shortlist has been screened, all its distinct candidates count toward first-hit cost. Under the clock budget a method can abstain or time out during proposal. Timing starts before observation processing, includes building the pool, inference, scoring and grading, and credits only verifications completed within 50 ms. The deadline is cooperative at bounded batch boundaries. Reported elapsed time includes any overshoot. Training and process startup are outside the per-case timer. Raw per-case records permit independent recounts.

## Reproduce on CPU

Use `Candidate.statistics()` to inspect operator counts, tree depth and node count for
either domain. `Candidate.euler_product()` returns the ordered numerator and denominator
trees in the formal indeterminate q. The score's A complexity term counts factors.

From the repository root, use the CPU PyTorch installation in the [PR #8 reproduction guide](AUTONOMOUS_INTELLIGENCE_REPRODUCTION.md#environment). Install the checkout with its research extra. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 before launching Python. The following commands use the same arguments in Bash and PowerShell, with the activated environment's Python. Choose a fresh output path for each run.

```sh
python -m blackstar.conjecture.study smoke runs/conjecture/smoke
python -m blackstar.conjecture.study final runs/conjecture/confirm
python -m blackstar.conjecture.review runs/conjecture/receipt --from-run runs/conjecture/confirm --regrade
python -m blackstar.conjecture.taste runs/conjecture/confirm runs/conjecture/taste
```

A run evaluates one model and one seed at a time and reloads each saved checkpoint before scoring. Interrupted directories retain completed evidence. A new run uses a fresh directory. The committed split manifest can be regenerated with `python -m blackstar.conjecture.study freeze runs/conjecture/design.json`. SHA-256 commits ordered records and canonical constructions. Inference APIs accept observations, training references and model weights. The local verifier accepts typed objects. The public NEXUS interface and its external input protocol are separate.

Every trial starts at `proposed`. Accepted sample checks add `numerically_screened` and `independently_stress_tested` to its history. A nonzero residual or coefficient mismatch yields `refuted`. Exact successful checks yield `symbolically_verified`. `invalid_expression`, `domain_error`, `resource_limit`, `timeout` and `unresolved` represent distinct failure or inconclusive outcomes. A proposal timeout before a complete candidate exists is recorded on the trial. All novelty reviews start as `unreviewed`. The interface reserves `formally_proved` for qualified external proof evidence.

### Windows 11 laptop qualification

Use the PR #9 checkout and the CPU-only `.venv` from the [Windows setup instructions](AUTONOMOUS_INTELLIGENCE_REPRODUCTION.md#windows-11-with-powershell). From the repository root, run this command in Windows PowerShell 5.1 or PowerShell 7.

```powershell
.\examples\qualify_conjecture.ps1
```

The runner prints a fresh output directory under `runs\conjecture`, then runs all 30 fits and 3,072 final trials sequentially on one logical CPU. It sets the thread counts in the study process. To use a different prepared interpreter or choose a fresh output directory, pass `-Python 'C:\path to venv\Scripts\python.exe'` or `-OutputDirectory 'D:\research runs\qualification-01'`.

Open **`comparison.md`** in the printed directory for the side-by-side results. `comparison.json` contains numeric values, signed differences and replay digests. `resources.json` records the OS, processor, interpreter, package versions, source revision and sample count. `system-memory.csv` records a baseline immediately before the study starts, a sample every half second and a final sample on exit. Runs keep their original evidence, including the partial memory trace if the study fails.

| Measurement | Scope |
|---|---|
| Study elapsed seconds | The registered study timer covers manifest creation, training, checkpoint reloads, inference, verification and result collection. |
| Study process CPU seconds | User and kernel CPU time consumed by the study process over the same interval. Time spent waiting can make elapsed time longer. |
| Peak process memory | The OS working-set high-water mark for the Python study process on Windows. The Linux counterpart is peak resident set size. Values use MiB. |
| Total system RAM use | OS-visible physical capacity minus available physical memory. The report gives starting use, maximum sampled use, increase over baseline and least available memory. This includes Windows and background programs. Brief spikes between samples can be missed. |

After measurement, the runner regrades local candidates, checks the H1–H6 decisions and compares weight, representation, candidate-budget and clock-hit digests. This review runs outside the study timers and memory trace. Timing-sensitive results can differ across machines. Review the differences alongside the decisions.

The **archived Linux wheel** column uses the historical replay. Its recorded elapsed time was 93.52 seconds and peak process memory was 398.40 MiB. The **instrumented Linux** column uses a separate run of this runner that also measured CPU seconds and system RAM. The comparison labels missing historical counters as unrecorded. The laptop run supplies the native Windows measurements. [Historical wheel receipt](results/conjecture/first/wheel_replay.json) · [Instrumented Linux measurements](results/conjecture/linux_qualification.json)


## Five-seed panel qualification

The [panel protocol](CONJECTURE_PANEL_PROTOCOL.md) covers S0–S7, matched raw and elapsed budgets, and A0–A10. With the same CPU environment installed, run the complete five-seed workload from the repository root in native Windows PowerShell.

```powershell
.\examples\qualify_conjecture.ps1 -Panels
```

Use `-Python` for another CPU interpreter and `-OutputDirectory` for a fresh run folder. This option fits and freezes each checkpoint, draws S6, evaluates all registered cases and writes the statistical report. It uses one logical CPU with sequential workers. Windows starts a fresh interpreter for each worker. Allow time and disk space for the raw receipts.

Open `comparison.md` in the printed folder for elapsed and CPU seconds, the highest individual process working set, and whole-system physical RAM use. `comparison.json` adds scientific evidence and the per-metric difference from Linux. OS CPU counters cover the study process and its children. Peak process memory is the maximum across the study parent and its individual workers. The host sample in `system-memory.csv` includes other applications. Sub-second system peaks can fall between samples. After timing, the runner checks ordered count-limited evidence, clock decisions, model tensor digests, the post-freeze challenge and hypothesis decisions. The original three-seed workload remains available through the default invocation in the preceding section.
