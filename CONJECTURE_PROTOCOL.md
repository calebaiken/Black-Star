# Black Star Conjecture Lab · research registration 1

The inspected base is the open PR #8 head, 360bedb13d339891eaadf7851bdd1fe0b7e98b4c, also the requested reference. Its comparison branch is research/jepa-auxiliary. The fresh checkout had no local edits. The other research refs concern Academy II, its follow-up, geometric reasoning, geometric composition and JEPA. The transfer and verification refs and main carry earlier work. This is an opt-in v0.6.0 research candidate on package 0.5.0.

## Scope and observation boundary

Operational mathematical intuition means proposing useful, verified relationships from unfamiliar constructions more efficiently than competitive non-neural algorithms. Each case counts at most one discovery. A discovery here is a bounded benchmark rediscovery. Priority in the literature requires separate review. No cognitive inference follows.

| Experiment | Supplied knowledge and grammar | Observations at inference | Learned decisions | Deterministic reconstruction and filters | Verification-only information |
|---|---|---|---|---|---|
| A, finite-part partition identities | Dimensionless formal q. Positive part sizes 1–12, permitted residues in a finite interval, optional multiplicity caps, independent colors. Candidate products of up to three distinct signed Euler factors. | First 13 integer coefficients from restricted-part dynamic programming. | Signed factors, emission order, stop probability and/or pool compatibility. | Sort factors, reject repeated sizes, decode products. Exact baseline recursively strips factors using the observed prefix. | Full restriction, further exact coefficients and independently multiplied rational polynomials. |
| B, continuous polynomial first integrals | Dimensionless autonomous planar fields on real x,y. Up to three signed nonconstant monomials from the fixed basis. Global scale and additive constant fixed by the grammar. | Ordered (x,y,dx/dt,dy/dt) samples at a fixed grid. Derivatives are supplied measurements. | Signed monomials, stop and/or pool compatibility. | Sort terms, fix orientation, discard constant candidates. Sparse linear algebra control fits the supplied basis from field samples. | Full polynomial field, fresh probe points, exact Lie derivative and planted expression. |
 
Each candidate carries the same verification obligation regardless of confidence. Rank mode gets a label-independent explicit pool. Construct mode expands legal actions from an empty prefix, with a stop action. Structural scoring uses only the training archive, grammar and observations. Verification results and evaluation family names never feed the proposer. Per-candidate evidence includes the expression, construction and target match, independent status, effort and timing. Separate collapse, within/between-family and representation-perturbation diagnostics are computed after inference.

## Frozen comparison

Make deterministic, disjoint membership assignments before fitting. Train only on two-term constructions. For A the familiar families combine two unrestricted sizes or one capped size. Hold back the composition of a capped and an unrestricted size. For B the familiar families combine two univariate terms or one pure and one mixed term. Hold back the interaction of two pure terms and a mixed term. Reject canonical duplicates and overlapping observations across splits. This tests a construction and length shift together. Printed public splits become regression cases after evaluation.

Train on all eligible training rows, using paired seeds 17, 43 and 71, 60 optimizer updates per fit, batch size eight, Adam at 0.003. Use the last weights. Five arms share initialization, candidate language and ordered batches: observation-only decoder, joint ranking without auxiliary losses, alignment, predictive training and their combination. Rank loss uses mismatched observations/candidates and one-sign or one-atom hard negatives. Predictive targets are detached symbolic encodings. Anti-collapse uses a per-channel standard-deviation floor. Training and inference costs are measured separately. No hyperparameter selection on final data. Smoke runs use a separate split and fewer updates. Optional H7 is deferred.

For each domain, mode, family, and seed retain individual paired cases. Primary learned arm is the combined model. Rank against the full grammar-derived pool. Construct using width-8 beam search. Include uniform, complexity-first and observation-driven algebraic controls. Withhold candidate verification from all search algorithms. Count at most eight distinct submitted candidates per case. Charge any candidate consistency screens within this same shortlist, and publish pool size and search work separately. Report exact discoveries, equality to the planted construction, first hit and capped cost (nine for failure). H6 uses a second run with a 50 ms elapsed budget per case, including proposal, optional scoring, and verification; late completions earn no credit. Use one CPU thread, sequential fits and no accelerators. Timing is machine-specific. The registered count run and clock run are distinct.

## Independently falsifiable tests

For each comparison report paired effects within each domain and mode, with familiar and withheld strata separate. Report every seed. Small finite panels only support descriptive qualification. Primary decisions below use the withheld stratum and must hold in both domains and modes at each seed. A tie fails a strict improvement. Do not substitute an easier comparator after scoring.

| Hypothesis | Registered criterion |
|---|---|
| H1, selection | Verified case rate within eight attempts strictly exceeds every non-neural control. |
| H2, structural generalization | At least one nontrivial symbolically verified held-construction discovery per domain and mode at every seed. Also publish planted recovery to show alternate valid answers. |
| H3, aligned representations | Alignment arm beats both observation-only and joint/no-auxiliary on verified rate. |
| H4, latent prediction | Predictive beats joint/no-auxiliary and combined beats alignment on verified rate. |
| H5, search effort | Combined has lower mean capped first-hit cost than every non-neural control. |
| H6, clock efficiency | Combined beats every non-neural control on verified rate within the common elapsed budget. |
| H7, transfer | Deferred. A future registered matched pretraining control must improve target-domain discovery. |

Qualification for a computational-usefulness claim requires H1, H2, H5 and H6, plus successful qualification on the specified Windows machine. H3 and H4 stand independently. Missing resource measurements or an untested host leave platform qualification open. Preserve first measurements including timeouts, refutations and complete failures. A symbolically verified identity in the bounded formal domain or zero polynomial Lie derivative is sufficient for a benchmark hit. Finite agreement alone is insufficient. Reserve formal proof status for qualified proof infrastructure.

## Prior evidence and reuse

PR #8 reports accurate derivatives with redundant or compensating steps, failure on unfamiliar structures, library-dependent sparse identification and a proof-ranking tie with edit distance. Its matched JEPA study improved state measures while degrading phase. These are historical observations. Here the exact solver sees the same samples, each arm faces the same grammar, and the construction match is scored alongside validity. Stratified outcomes and representation diagnostics can disagree. The implementation can reuse AXIOM exact expression trees, JEPA covariance diagnostics and Black Star checkpoint digests. Existing SENTINEL/geometry verifiers have different claims and domains. Legacy runners bind their manifests and checkpoint inventories to the earlier protocols. The new local runner, certification paths and output namespace keep those commitments intact.
