# Discovery protocol and preregistration

Experiments A and B retain their original H1–H6 endpoints, exact graders, S0–S7 assignments, five paired seeds, 25 ms clock budget and K of 1, 4 and 16. H7 was deferred in those registrations. Their full controls, budgets and failure rules are in [the panel protocol](CONJECTURE_PANEL_PROTOCOL.md). This extension tests H7 prospectively on a different, bounded population. It does not revise any historical decision.

The A/B qualification gate requires positive mathematical fixtures, rejection of counterexamples, semantic disjointness and observation-only reconstruction in each domain. The 38 existing conjecture tests passed before development. Eleven additional mathematical fixtures and ten profile/integrity tests passed before the full transfer study. A two-domain pilot used three seeds, 128 updates, a raw cap of 64 and separate evaluation parents. It gave exact control hits on 27/27 trials per domain, scratch hits of 0/27 in A and 8/27 in B at K=16. These development results and Linux resource profiling established feasibility. All final hyperparameters and parents were then frozen. [Machine registration](results/discovery/registration.json) · [Immutable manifest](results/discovery/registered_manifest.json.gz)

## Transfer conditions

All fits allocate the same two input adapters, shared residual encoder and two signed-action/length heads. Each qualification fit has two 320-update phases with batch 16, Adam at 0.002 and gradient clipping at norm 2. Reset optimizer moments at the midpoint in every condition. Use the final weights. Score all cases at a fixed raw budget of 256 and take the registered prefix at 16. Measure training cost separately. The CPU ceiling is 180 active fit seconds per condition. Equal operations, presentations and parameter allocation constrain compute. Actual CPU seconds can vary.

| Condition | First phase | Second phase |
|---|---|---|
| C1, C2 | Target A or B | Same domain with different training parents |
| C3, C4 | A for C3, B for C4 | B for C3, A for C4 |
| C5 | Equal alternating batches from A and B | Same mixture on disjoint phase-two parents |
| C6 | Unrelated fixed random linear multilabel problem through the other adapter/head | Target |
| C7 | Other mathematical domain | Target, holding shared weights fixed; execute backward and discard shared gradients before Adam |
| C8 | Other mathematical domain with a cyclic label derangement | Target with correct supervision |

C5, C6, C7 and C8 run in both target orientations. Only the shared encoder can carry learned parameters from the source into the target path of a sequential transfer model. Training begins from matched initialization at each seed. All arms receive exactly 10,240 presentations and 64 distinct training parents or synthetic input identities per fit. The scratch control has twice the target-domain exposure of C3/C4. C6 and C8 match second-phase target exposure. The unrelated source has a different mathematical task difficulty. Functional and numerical adaptation time, active optimizer parameter counts and branch use can differ.

A observation rows are exact coefficients of degrees 0–24, B rows are 16 integer points with two coordinates and two velocities. Labels enter supervised loss only. The ranker receives the frozen observation and public grammar. It scores the complete domain pool, emits the top K and receives no verification feedback. Exact reconstruction and uniform search see the same observations. The grader sees the system, emits a status and a replayable certificate or counterexample, and never uses a network score. Every completed emitted word occupies a raw slot including invalid or duplicate words. Finite-only screening has its own status. Domain-specific results retain their units and denominators.

## Endpoints and uncertainty

Use seeds 17, 43, 71, 101 and 139 on common parents. The primary endpoint is family-weighted verified Discovery@16 on the two excluded construction families of each target domain. Compare each transfer direction with scratch, C6 and C8. Use the paired difference in discovery, resampling families, parents within families and paired seed indices together for 999 replicates. Require a positive effect, positive lower 95% interval endpoint and one-sided family sign test with Holm correction across six contrasts to qualify each direction. With two structural families per domain the minimum nominal p-value is 0.25. A confirmatory general transfer claim is beyond this panel's statistical resolution. The point estimates, uncertainty and controls can still describe direction and magnitude.

Measure forgetting on the same withheld **source** parents using midpoint and final weights. A decline of at least 20 percentage points with a decline at every seed is the registered descriptive catastrophic-forgetting threshold. Report any smaller negative effects. All frozen cases, including exhaustion and timeout, remain in the denominator. Midpoint evaluation is performed after training from a retained snapshot. Results do not affect training, grammar or candidate selection. The extended profile is explicitly invoked and exploratory.
