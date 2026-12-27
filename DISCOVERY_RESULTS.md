# Discovery results

## Five-seed transfer qualification

Neither pretraining direction improved the registered structural endpoint over scratch, unrelated pretraining and shuffled-source pretraining. For transfer into invariants, the family-weighted difference from scratch was **−8.3 percentage points** with a grouped 95% interval of **[−31.7, 0.0]**. For transfer into partitions both methods recovered zero structural cases at 16 proposals. All six adjusted directional p-values were 1.0. [Preregistration](DISCOVERY_PROTOCOL.md) · [Paired differences and intervals](results/discovery/qualification/statistics.json)

Each entry below is an exact discovery within 16 raw proposals. A contributes 18 held-out parents at five seeds, 12 of them structural. B contributes 16 parents at five seeds, ten structural. “All” includes the six familiar parents per domain; repeated seeds do not increase the number of mathematical parents.

| Training or control | A all /90 | A structural /60 | B all /80 | B structural /50 |
|---|---:|---:|---:|---:|
| C1/C2 · scratch | 22 | 0 | 27 | 13 |
| C4/C3 · other domain then target | 10 | 0 | 16 | 8 |
| C5 · joint | 10 | 3 | 15 | 5 |
| C6 · unrelated pretraining | 9 | 0 | 19 | 11 |
| C7 · shared core frozen in fine-tuning | 13 | 0 | 12 | 6 |
| C8 · shuffled-source labels | 8 | 0 | 20 | 10 |
| Randomly initialized ranking | 0 | 0 | 4 | 2 |
| Uniform enumeration | 2 | 2 | 4 | 2 |
| Exact reconstruction | 90 | 60 | 80 | 50 |

Scratch training improved the observed B structural count over untrained ranking from 2/50 to 13/50. Joint training recovered three structural A trials. The strongest symbolic control verified a relationship on every parent. On B it recovered the planted expression in 75/80 trials at 16. On the other five trials it found another valid first integral. At 256 proposals, scratch reached 66/90 A and 75/80 B, while sequential transfer reached 43/90 A and 71/80 B. [Per-instance receipts](results/discovery/qualification/per_instance.json.gz) · [Per-family and seed receipts](results/discovery/qualification/per_family_seed.json.gz) · [All controls](results/discovery/qualification/per_seed.json)

The B-target transfer effect relative to unrelated pretraining was −5.0 points [−25.0, +6.7], and relative to shuffled pretraining it was −3.3 points [−20.0, +5.0]. The corresponding A-target differences were zero. For B → A fine-tuning, source-domain structural discovery changed by −3.3 points [−18.3, +6.7]. For A → B, the source difference was zero. Neither crossed the registered catastrophic-forgetting threshold. [Paired comparisons](results/discovery/qualification/statistics.json)

![Transfer effects and source retention with 95% intervals](results/discovery/figures/transfer-effects.png)

## Mathematical outcomes

The qualification run completed 60 fits with 38,400 optimizer updates and 614,400 training presentations. All 1,870 benchmark sessions completed. A separate implementation recomputed Euler exponents or differentiated each basis monomial with SymPy. It matched all 433,794 refuted submissions and all 1,586 verified submissions. Among the 46 distinct verified parent/program pairs, 18 were planted A identities, 16 were planted B invariants and 12 were other B invariants functionally dependent on their plants. On one field with H=x⁵+x⁶−x⁷, the x velocity vanishes identically. Both x⁶ and x⁶−x⁷ are then conserved. This explains how an exact success can recover different support. [Verification certificates](results/discovery/qualification/certificates.json.gz) · [Counterexamples](results/discovery/qualification/counterexamples.json.gz) · [Independent regrade](results/discovery/qualification/regrade.json)

Unsigned support and verified recovery also differed for the learned arms. B transfer proposed the right unsigned support in 20/80 trials at 16 and recovered the signed plant in 16/80. The B scratch model recovered both in 27/80. The completed new sessions left no proposed mathematical relationship awaiting an exact verdict. External novelty review was not performed. [Support recovery figure](results/discovery/figures/support-recovery.png) · [Ordered proposal evidence](results/discovery/qualification/proposals.jsonl.gz)

## Earlier registered experiments and development pilot

In the original three-seed study the combined proposer recovered one withheld invariant on its eighth constructed proposal at one seed and zero withheld partition identities. The symbolic controls recovered all withheld cases on their first proposal. On the later S0–S7 panel the combined ranker achieved 0/60 structural A and 7/60 structural B at 16 raw proposals. Exact reconstruction achieved 45/60 and 60/60. Three structural A targets were unreachable. Under 25 ms the ranker reached 44/60 A and 57/60 B against the same symbolic totals. The latent ablations had small arm-dependent changes, with no registered H3 or H4 benefit. The new transfer cohort is separately constructed and fully reachable. [Three-seed results](CONJECTURE_REPORT.md) · [Five-seed results and ablations](CONJECTURE_PANEL_REPORT.md)

On the new three-seed development pilot, scratch achieved 0/27 A and 8/27 B at 16, including zero withheld-family discoveries in both domains. Exact controls achieved 27/27 in each. The smoke profile exercised both pipelines and exact controls with one seed. [Pilot results](results/discovery/pilot/per_seed.json) · [Smoke results](results/discovery/smoke/per_seed.json)

## Qualification assessment

| Criterion | Outcome and evidence |
|---|---|
| Q1 implementation correctness | **QUALIFIED within the bounded, tested domains on Linux.** Exact fixtures, negative controls, leakage injections, resume tests and independent regrading passed. Native laptop qualification is pending. |
| Q2 learned discovery signal | **FAILED to establish reliable superiority in both domains.** Scratch improved some B ranks. The earlier combined model did not reliably beat shuffled supervision and untrained ranking across structural domains. |
| Q3 competitive discovery | **FAILED.** The exact reconstruction control led or tied all registered primary comparisons. |
| Q4 structural generalization | **FAILED for sustained competitive improvement.** Verified recoveries exist on unseen constructions. The proposed advantage over the strong baseline did not persist. |
| Q5 computational usefulness | **FAILED in the registered clock comparison.** The learned ranker did not beat the exact controls under matched end-to-end search time. |
| Q6 representation transfer | **Tested; qualification FAILED.** Neither direction met the endpoint. General transfer remains **INCONCLUSIVE** with two structural families per direction. |
| Q7 research discovery | **NOT ASSESSED.** Exact synthetic recoveries were verified. Independent external prior-art review was not undertaken. |

## Figures

[Discovery@K](results/discovery/figures/discovery-at-k.png) · [Discovery versus measured CPU](results/discovery/figures/discovery-cpu.png) · [Structural generalization](results/discovery/figures/structural-generalization.png) · [Candidate complexity](results/discovery/figures/candidate-complexity.png) · [Latent effective rank](results/discovery/figures/latent-rank.png) · [Verification categories](results/discovery/figures/verification-outcomes.png) · [Conservation-law support recovery](results/discovery/figures/support-recovery.png) · [Memory versus target complexity](results/discovery/figures/memory-complexity.png) · [Bidirectional transfer](results/discovery/figures/transfer-effects.png)

The CPU and latent-rank figures use the earlier matched-clock panel. The remaining figures use the new transfer qualification receipts. [Reproduction](DISCOVERY_REPRODUCTION.md) · [Limitations](DISCOVERY_LIMITATIONS.md)

## Independent replay and follow-up

A new PowerShell-on-Linux execution reproduced all 1,200 recorded segment tensor digests and all 1,870 ordered proposal/verdict logs. Native Windows qualification is still open. The optional isolated NEXUS sample independently verified one accepted identity per domain and contradicted the B negative. It returned **UNSUPPORTED** for the selected A negative because its expanded polynomial exceeded the generic verifier's budget. The exact Euler check and the recorded mismatching coefficient refuted that same A word. Both outcomes are retained. [Replay receipt](results/discovery/linux_replay.json) · [Isolated checks](results/discovery/qualification/isolated_claims.json)

The next experiment should separate choosing the right monomials from assigning their signs in B. Sequential transfer selected the right support four more times than it recovered the signed plant at K=16. Compare a learned sign head with exact coefficient reconstruction under the same raw and CPU budgets. Stratify fields with a stationary coordinate separately so dependence on a single coordinate can be measured directly. For a new transfer test, increase independent construction mechanisms and distinct training parents before increasing repeated presentations. Preregister the detectable effect and family count before generating the next held-out panel.
