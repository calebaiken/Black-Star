# What did the conjecture proposer discover?

The algebraic controls recovered every withheld identity and invariant on their first submission. The combined neural model recovered one withheld invariant on its eighth submission at seed 43. It recovered zero withheld partition identities. None of the six preregistered criteria passed across both domains, both modes and all three seeds. This finite study supplies no evidence of a computational advantage for the learned proposer under the tested conditions. Cross-domain transfer remains untested. [Registration](CONJECTURE_PROTOCOL.md) · [Complete paired contrasts](results/conjecture/first/outcome.json)

## First evaluation

The frozen panel has 32 distinct observations. Each domain contributes four cases from each of two familiar families and eight from one withheld construction family. Seeds 17, 43 and 71 repeat the same cases. All learned arms trained on two-term targets. The withheld constructions have three terms. Training used 73 distinct A records and 50 B records. Both term count and mathematical construction change on the withheld panel. The results cannot identify the separate effects of these two shifts.

Each cell below shows verified cases for the combined model, in seed order. The control column gives the count achieved by the algebraic control **at each seed in each mode**. A count of four or eight means every case in that row succeeded. Each method had eight mathematical candidate evaluations available. All independently verified candidates in this panel also matched the planted expression.

| Experiment and construction | Cases | Rank a complete grammar pool | Construct by beam search | Algebraic control |
|---|---:|---:|---:|---:|
| A · two unrestricted sizes | 4 | 2, 1, 3 | 1, 2, 3 | 4 |
| A · single capped size | 4 | 0, 0, 0 | 0, 0, 0 | 4 |
| A · capped plus unrestricted, withheld | 8 | 0, 0, 0 | 0, 0, 0 | 8 |
| B · separable polynomial | 4 | 0, 0, 0 | 0, 1, 0 | 4 |
| B · pure and mixed monomials | 4 | 0, 1, 0 | 0, 1, 0 | 4 |
| B · two pure terms plus interaction, withheld | 8 | 0, 0, 0 | 0, 1, 0 | 8 |

The single withheld success was **H(x,y) = x³ + y³ + x²y**. The exact polynomial Lie derivative vanished. Its reported plausibility was 0.00596. The same seed's unrestricted pool ranking missed it. Beam search produced a smaller set of completed expressions for reranking. Both modes received the same measurements. The count and clock runs found the same invariant at this seed. This is one distinct rediscovery. On another withheld field, the combined model assigned 0.620 to y³ − x²y². Its Lie derivative was −6 at (1,1), which refuted the proposal on the first probe. [Case-level candidate receipts](results/conjecture/first/trials.json.gz)

A post-evaluation count of submitted term lengths helps explain the construction failure. Across the two modes and three seeds, the combined model submitted 384 proposals for each withheld domain. Its A proposals contained 49 singletons and 335 pairs. Its B proposals contained 16 singletons, 365 pairs and only three triples. Every withheld target required three atoms. The grammar permits triples and the exact field verification also accepts other valid nonconstant first integrals. These observations describe what the proposer emitted. They do not distinguish the effects of supervision, decoder termination and shortlist scoring.

## Efficiency, representations and qualification

| Hypothesis | Result on the withheld families |
|---|---|
| H1 · selection | The algebraic controls reached 8/8 for every domain, mode and seed. Uniform and shortest-first search found zero. The combined model's highest count was 1/8. |
| H2 · structural generalization | One verified held-construction invariant at one seed missed the registered per-domain, per-mode, per-seed criterion. |
| H3 · aligned representations | The alignment-only, observation-only and joint/no-auxiliary arms each found zero withheld relationships in both modes. |
| H4 · predictive training | Prediction alone tied the joint control at zero. Adding prediction to alignment yielded the single B construction success. The registered comparison failed. |
| H5 · first-hit effort | The algebraic controls had mean capped cost 1. The combined model scored 9 for A in both modes and B in ranking. B construction averaged 8.96, with a cost of 9 assigned to failure. |
| H6 · elapsed budget | The 50 ms experiment retained all algebraic-control discoveries and the single neural success. The combined model timed out on every withheld A ranking trial. |
| H7 · cross-domain transfer | Deferred in the registration. |

The wall-clock measurement includes inference, pool generation or beam expansion, scoring and verification. The mean combined-model elapsed times on the withheld cases were 54.31 ms for A ranking, 4.05 ms for A construction, 39.36 ms for B ranking and 8.47 ms for B construction. Cooperative cancellation can finish after 50 ms. Late grades earn zero credit. Corresponding algebraic times were 3.23, 0.07, 3.89 and 1.85 ms. Ranking rebuilt and scored up to 1,024 A or 580 B candidates. On the count run, learned construction scored 24 completions per withheld case. These internal scores incur CPU time. The eight-candidate budget measures distinct submissions for mathematical evidence. [Results by family, method, seed, mode and budget](results/conjecture/first/by_family.csv)

The combined model's 64-dimensional observation codes had effective rank 3.28–3.57 in A and 3.44–3.93 in B. Its symbolic codes had effective rank 3.64–4.94 in A and 3.88–4.27 in B. All six fits cleared the variance collapse flag. In A, reversing commuting terms gave cosine similarities of 0.76–0.80. Changing one term's sign gave 0.53–0.76. In B those ranges were 0.64–0.77 and 0.38–0.51. For B at seed 17 the average symbolic similarity within family was 0.302 and between families was 0.321. Positive variance, sign sensitivity and exact verifier competence coexisted with weak hypothesis selection. [Diagnostics, paired batch and weight digests](results/conjecture/first/fits.json.gz)

The development-only score sensitivity panel evaluated six cases per domain, repeated across three seeds. With all five weights active, rank and construct each found six A case-seed hits and two B hits. Removing the log-plausibility term reduced ranking to zero in both domains and brought construction to seven A and three B hits. The construction beam still used learned action probabilities in this ablation. Removing any other individual score component left those discovery counts unchanged. Consistency reranks a shortlist after its candidates have already consumed the evidence budget. No development score selected a new final model. [Ablations by seed and family](results/conjecture/taste/by_family.csv)

## Evidence and execution

The preregistration commit is `aff878f`. Evaluation used `7ac9379b9a6761024b02536678d3d69545da7d1f`, based on the observed PR #8 head `360bedb13d339891eaadf7851bdd1fe0b7e98b4c`. Training, qualification and first-result files for this experiment have their own namespace. The historical PR #8 results are documented in its [report](AUTONOMOUS_INTELLIGENCE_REPORT.md).

The 30 final fits each used 255,449 allocated parameters, 60 optimizer updates and 480 example exposures. The CPU runner reloaded each checkpoint before evaluation. The final run took 82.46 seconds including 26.03 seconds for fitting and checkpoint reloads. Peak process resident memory was 396.83 MiB. The host was Linux x86-64 on an Intel Xeon Platinum 8573C. The process was pinned to one core with a 6 GiB virtual-address-space ceiling. The runtime used Python 3.12.14, PyTorch 2.16.0+cpu, NumPy 2.5.5 and SymPy 1.14.0. This records Linux process memory. Native Windows 11 execution and total system usage on the target 8 GB laptop remain unqualified. Package version is 0.5.0. [Execution manifest](results/conjecture/first/manifest.json)

Recounting all 3,072 trial records reproduced every criterion. Exact regrading reproduced the terminal mathematical statuses of all 20,195 completed grades across both budgets. Those comprise 19,657 refutations and 538 symbolic verifications, counting repeated candidates across methods, budgets and seeds. Five additional candidate checks reached their deadline. The trial-level timeout flag also captures search timeouts before a candidate reaches verification. These are rediscoveries in a supplied finite library. Novelty review is open for every proposal. [Verifier guarantees and information flow](CONJECTURE_LAB.md)

A wheel built from the locked evaluation commit ran the full study again from a separate installation. All 30 weight digests, all 30 representation diagnostics and every non-timing field of all 1,536 count-budget trials matched. Six of the 1,536 clock-budget hit decisions changed, all on familiar-family ranking trials. The decisions on H1–H6 agreed. This is a same-code, same-host repeat. The subsequent input-adapter checks cover floating samples and shorter observation prefixes outside the registered panel. The original measurements remain attached to their evaluation commit. [Wheel replay receipt](results/conjecture/first/wheel_replay.json)

Run the following command from the repository root to recheck the retained results.

```sh
python -m blackstar.conjecture.review results/conjecture/first --regrade
```

The repository suite passed 1,198 tests on the pinned CPU stack. Both Ruff checks passed.
A stochastic smoke run exercised all five score components across 384 trials. A checkpoint
rescore with the extended input adapters matched every non-timing field of the original
1,536 count-budget trials.
