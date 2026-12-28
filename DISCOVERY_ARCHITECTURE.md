# Discovery architecture

At the start of this extension, PR #9 was at `0e9ed8b61d1a3c519ee5f7badca0b24b6f9da1fd`. Its base PR #8 still pointed at `360bedb13d339891eaadf7851bdd1fe0b7e98b4c`. Inspection covered the experiment index, project state, reproduction guide, registered panel protocol, model, verifier and archived results. The first and five-seed studies remain separately reproducible.

| Existing component | Reuse |
|---|---|
| AXIOM trees and conjecture IR | Checked arithmetic, rational guards, stable hashing and signed bounded candidate words |
| Conjecture domain generators | Exact colored-partition counting, polynomial fields and dimensionless observations |
| Panel verification and equivalence audit | Exact Euler-factor equality, polynomial Lie derivative, functional independence, observation-only reconstruction and target orbits |
| Autonomy, JEPA and geometry | Historical controls and diagnostics, dataset commitments, canonical weight digests and immutable receipts |
| NEXUS v2 and SENTINEL | Isolated verification of external declarative mathematical claims |
| Panel study and qualification runner | Historical matched-budget outcomes, per-seed resources, memory sampling and Linux replay |

The new profile runner uses the established `blackstar.conjecture` mathematics through a separate `blackstar.discovery` package. Scientific controls and their information flow are specified in [the protocol](DISCOVERY_PROTOCOL.md).

## Representations and proposal path

The historical studies compare sequence embeddings, structured symbolic encodings, joint alignment and stopped-target latent prediction. Their encoders, signed-action grammar, beam/random constructors, taste score and independent verifiers are documented in the [original lab guide](CONJECTURE_LAB.md) and [five-seed protocol](CONJECTURE_PANEL_PROTOCOL.md). Their checkpoints and measurements use the original implementations.

The new transfer network has a private 64-input adapter and a private 27-output head for each domain. A supplies 25 signed log-magnitude coefficients padded to 64 positions. B supplies 64 signed log-magnitude values from 16 ordered coordinate/velocity rows. Zero is preserved. The fixed transform is sign(v) log(1+|v|)/8, independent of the evaluation population. In qualification each private adapter maps to width 64. The shared residual block applies layer normalization, two 64 × 64 linear maps and tanh nonlinearities. Each head predicts 24 signed-atom logits and three length logits. The full model has 20,278 parameters. Smoke uses width 32 and 8,118 parameters.

C1–C8 rank complete expressions from the public grammar. A has 1,024 programs and B has 580. Masked, canonical support and sign assignments cap words at three atoms. Stable ordering breaks ties. Candidate construction is evaluated separately by A10 in the earlier panel. A whole-pool score is computational work even if only 16 words are submitted. For the transfer runs the ranker receives no feedback while generating its ranked list. Independent verification then records every emitted word and its outcome.

## Execution and state

The CLI starts one study process under an OS process-tree monitor. Training is sequential in-process with zero DataLoader workers. During evaluation at most one additional mathematical worker is alive. It accepts bounded batches over a local pipe. The parent polls a deadline and can terminate and join the worker on Linux or Windows. Independent checking of external files uses the isolated NEXUS v2 path instead. Sampled limits and their scope are described in [the resource report](DISCOVERY_RESOURCE_REPORT.md).

A local SQLite file holds name-addressed segment receipts, checkpoint bytes, optimizer moments, midpoint and final snapshots, and session logs. Each transaction publishes a complete boundary. A platform file lock admits one study writer, and reports read committed sessions. Checkpoint loads verify the stored byte digest and bind to the regenerated manifest, source and effective config. Batch permutations are deterministic functions of seed, phase and position. The compact export records tensor and file digests separately and omits the large mutable working database. [Reproduction commands](DISCOVERY_REPRODUCTION.md)
