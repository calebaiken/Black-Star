# Paired primary comparisons

Each difference is the named method’s mean minus the comparator’s mean. ↑ and ↓ mark
the registered direction. Brackets contain the central 95% paired percentile interval
from 4,000 crossed seed and whole-group resamples. The confirmation column uses five
seeds. The pilot column uses three other seeds. All values are fractions or original
metric units. [Full precision and individual differences](primary.csv) include both stages.

“Supports” requires the interval to exclude zero in the expected direction.
“Opposite” is a descriptive flag for an interval wholly on the other side.
Neither is a multiplicity-adjusted test. Constant differences give degenerate intervals.
Displayed magnitudes below 10⁻¹⁴ round to zero. Repeated views do not increase n.
For routes, n counts long motifs. For height, the same reach fits are reused.
The eight matched-auxiliary effects in signals form **one** joint criterion.

See the [protocol](../../../AUTONOMOUS_INTELLIGENCE_PROTOCOL.md), [follow-ups](../../../AUTONOMOUS_IDENTIFICATION_FOLLOWUPS.md)
and [interpretation](../../../AUTONOMOUS_INTELLIGENCE_REPORT.md) for supplied controls and scope.

## A–B · Held-out product and chain

[All confirmation endpoints](../programs/confirm/review/means.csv) · [Paired seed differences](../programs/confirm/review/paired.csv)

| Panel (n) | Method / comparator | Endpoint | Pilot Δ | Confirmation means | Confirmation Δ [95%] | Direction |
|---|---|---|---:|---:|---:|---|
| `combo` (32) | `pointer` / `global` | whole plan ↑ | 0.875 | 0.99375 / 0 | 0.99375 [0.9625, 1] | supports |
| `combo` (32) | `pointer` / `global` | verified ↑ | 0.875 | 0.99375 / 0 | 0.99375 [0.9625, 1] | supports |
| `combo` (32) | `attention` / `pointer` | whole plan ↑ | 0.020833 | 1 / 0.99375 | 0.00625 [0, 0.0375] | inconclusive |
| `combo` (32) | `attention` / `pointer` | verified ↑ | 0.020833 | 1 / 0.99375 | 0.00625 [0, 0.0375] | inconclusive |
| `combo` (32) | `iterative` / `pointer` | whole plan ↑ | 0.0625 | 1 / 0.99375 | 0.00625 [0, 0.0375] | inconclusive |
| `combo` (32) | `iterative` / `pointer` | verified ↑ | 0.0625 | 1 / 0.99375 | 0.00625 [0, 0.0375] | inconclusive |
| `combo` (32) | `pointer10` / `pointer` | whole plan ↑ | 0 | 0.99375 / 0.99375 | 0 [0, 0] | inconclusive |
| `combo` (32) | `pointer10` / `pointer` | verified ↑ | 0 | 0.99375 / 0.99375 | 0 [0, 0] | inconclusive |

## A–B · Changing one distant leaf

[All confirmation endpoints](../reach/confirm/review/means.csv) · [Paired seed differences](../reach/confirm/review/paired.csv)

| Panel (n) | Method / comparator | Endpoint | Pilot Δ | Confirmation means | Confirmation Δ [95%] | Direction |
|---|---|---|---:|---:|---:|---|
| `shallow` (48) | `upward6` / `pointer6` | both roots ↑ | 0.83333 | 1 / 0.38333 | 0.61667 [0.475, 0.74583] | supports |
| `shallow` (48) | `upward6` / `pointer6` | both verified ↑ | 0.64583 | 1 / 0.5375 | 0.4625 [0.32083, 0.60417] | supports |
| `distant` (48) | `pointer10` / `pointer6` | both roots ↑ | 0 | 0 / 0 | 0 [0, 0] | inconclusive |
| `distant` (48) | `pointer10` / `pointer6` | both verified ↑ | -0.020833 | 0.37083 / 0.39583 | -0.025 [-0.18333, 0.12927] | inconclusive |
| `distant` (48) | `upward10` / `upward6` | both roots ↑ | 1 | 1 / 0 | 1 [1, 1] | supports |
| `distant` (48) | `upward10` / `upward6` | both verified ↑ | 1 | 1 / 0 | 1 [1, 1] | supports |
| `distant` (48) | `upward10` / `pointer10` | both roots ↑ | 1 | 1 / 0 | 1 [1, 1] | supports |
| `distant` (48) | `upward10` / `pointer10` | both verified ↑ | 0.58333 | 1 / 0.37083 | 0.62917 [0.47083, 0.78333] | supports |

## A–B · Beyond the training height

[All confirmation endpoints](../height/confirm/means.csv) · [Paired seed differences](../height/confirm/paired.csv)

| Panel (n) | Method / comparator | Endpoint | Pilot Δ | Confirmation means | Confirmation Δ [95%] | Direction |
|---|---|---|---:|---:|---:|---|
| `pooled` (90) | `upward10_sweep` / `upward10` | both roots ↑ | 1 | 1 / 0 | 1 [1, 1] | supports |
| `pooled` (90) | `upward10_sweep` / `upward10` | both verified ↑ | 1 | 1 / 0 | 1 [1, 1] | supports |
| `pooled` (90) | `upward10_sweep` / `pointer10_extended` | both roots ↑ | 1 | 1 / 0 | 1 [1, 1] | supports |
| `pooled` (90) | `upward10_sweep` / `pointer10_extended` | both verified ↑ | 0.99074 | 1 / 0 | 1 [1, 1] | supports |

## C · Identifying conditional forces

[All confirmation endpoints](../laws/confirm/review/means.csv) · [Paired seed differences](../laws/confirm/review/paired.csv)

| Panel (n) | Method / comparator | Endpoint | Pilot Δ | Confirmation means | Confirmation Δ [95%] | Direction |
|---|---|---|---:|---:|---:|---|
| `clock_id` (20) | `basis` / `initial` | force NRMSE ↓ | -0.00099583 | 0.10409 / 0.10473 | -0.0006462 [-0.0055981, 0.0040667] | inconclusive |
| `clock_id` (20) | `basis` / `initial` | capped rollout ↓ | -0.022129 | 0.30714 / 0.32677 | -0.019631 [-0.033777, -0.0031776] | supports |
| `clock_id` (20) | `sparse9` / `sparse1` | force NRMSE ↓ | -0.091603 | 0 / 0.094508 | -0.094508 [-0.10595, -0.083419] | supports |
| `clock_id` (20) | `sparse9` / `sparse1` | capped rollout ↓ | -0.2848 | 5.7357e-07 / 0.27897 | -0.27897 [-0.29955, -0.2578] | supports |
| `clock_id` (20) | `basis` / `direct` | force NRMSE ↓ | -0.0062747 | 0.10409 / 0.11735 | -0.013265 [-0.019471, -0.0073552] | supports |
| `clock_id` (20) | `basis` / `direct` | capped rollout ↓ | -0.1685 | 0.30714 / 0.5485 | -0.24136 [-0.30095, -0.18639] | supports |
| `clock_id` (20) | `sparse9` / `basis` | force NRMSE ↓ | -0.10322 | 0 / 0.10409 | -0.10409 [-0.11571, -0.093174] | supports |
| `clock_id` (20) | `sparse9` / `basis` | capped rollout ↓ | -0.31321 | 5.7357e-07 / 0.30714 | -0.30714 [-0.33209, -0.28107] | supports |
| `graph_id` (20) | `basis` / `initial` | force NRMSE ↓ | 0.021553 | 1.362 / 2.026 | -0.66398 [-1.2567, -0.053642] | supports |
| `graph_id` (20) | `basis` / `initial` | capped rollout ↓ | -0.72411 | 0.26261 / 1.3571 | -1.0945 [-2.6994, 0.033453] | inconclusive |
| `graph_id` (20) | `sparse9` / `sparse1` | force NRMSE ↓ | -0.35108 | 0 / 0.33069 | -0.33069 [-0.35227, -0.30948] | supports |
| `graph_id` (20) | `sparse9` / `sparse1` | capped rollout ↓ | -0.2033 | 9.4143e-05 / 0.18626 | -0.18616 [-0.20794, -0.1633] | supports |
| `graph_id` (20) | `basis` / `direct` | force NRMSE ↓ | 0.064141 | 1.362 / 1.2666 | 0.095435 [-0.36771, 0.72222] | inconclusive |
| `graph_id` (20) | `basis` / `direct` | capped rollout ↓ | -0.25269 | 0.26261 / 0.50803 | -0.24542 [-0.35174, -0.050903] | supports |
| `graph_id` (20) | `sparse9` / `basis` | force NRMSE ↓ | -1.2003 | 0 / 1.362 | -1.362 [-2.0414, -0.91575] | supports |
| `graph_id` (20) | `sparse9` / `basis` | capped rollout ↓ | -0.19496 | 9.4143e-05 / 0.26261 | -0.26252 [-0.46241, -0.17311] | supports |
| `graph_id` (20) | `equivariant` / `direct` | force NRMSE ↓ | -0.083496 | 1.156 / 1.2666 | -0.11062 [-0.4328, 0.26317] | inconclusive |
| `graph_id` (20) | `equivariant` / `direct` | capped rollout ↓ | -0.17109 | 0.25028 / 0.50803 | -0.25775 [-0.30553, -0.2091] | supports |
| `graph_id` (20) | `potential` / `direct` | force NRMSE ↓ | -0.51171 | 0.66958 / 1.2666 | -0.597 [-0.74337, -0.38812] | supports |
| `graph_id` (20) | `potential` / `direct` | capped rollout ↓ | -0.22567 | 0.21616 / 0.50803 | -0.29187 [-0.36195, -0.22632] | supports |

## C · Weak repulsion

[All confirmation endpoints](../response/confirm/review/means.csv) · [Paired seed differences](../response/confirm/review/paired.csv)

| Panel (n) | Method / comparator | Endpoint | Pilot Δ | Confirmation means | Confirmation Δ [95%] | Direction |
|---|---|---|---:|---:|---:|---|
| `graph_id_repulsive` (32) | `weighted` / `basis` | force NRMSE ↓ | -0.85737 | 0.76075 / 1.7215 | -0.96076 [-1.5434, -0.53152] | supports |
| `graph_id_repulsive` (32) | `weighted` / `basis` | twin skill ↑ | 2.4768 | -2.3952 / -3.782 | 1.3868 [0.82327, 2.057] | supports |
| `graph_id_repulsive` (32) | `relative` / `weighted` | force NRMSE ↓ | -0.68126 | 0.23444 / 0.76075 | -0.52631 [-0.73379, -0.3259] | supports |
| `graph_id_repulsive` (32) | `relative` / `weighted` | twin skill ↑ | 3.6369 | -0.21002 / -2.3952 | 2.1852 [1.3608, 3.1008] | supports |
| `graph_id_repulsive` (32) | `anchor` / `relative` | force NRMSE ↓ | -0.024208 | 0.21055 / 0.23444 | -0.02389 [-0.04093, -0.010045] | supports |
| `graph_id_repulsive` (32) | `anchor` / `relative` | twin skill ↑ | 0.175 | -0.049358 / -0.21002 | 0.16066 [0.043367, 0.30681] | supports |
| `graph_id_repulsive` (32) | `trend` / `anchor` | force NRMSE ↓ | -0.12677 | 0.079198 / 0.21055 | -0.13135 [-0.14614, -0.11679] | supports |
| `graph_id_repulsive` (32) | `trend` / `anchor` | twin skill ↑ | 0.85697 | 0.91832 / -0.049358 | 0.96768 [0.82619, 1.0731] | supports |

## D · Latent dynamics

[All confirmation endpoints](../signals/confirm/review/means.csv) · [Paired seed differences](../signals/confirm/review/paired.csv)

| Panel (n) | Method / comparator | Endpoint | Pilot Δ | Confirmation means | Confirmation Δ [95%] | Direction |
|---|---|---|---:|---:|---:|---|
| `joint` (32) | `matched` / `base` | state NRMSE ↓ | -0.013069 | 1.1024 / 1.1179 | -0.015497 [-0.029894, -0.0021313] | supports |
| `joint` (32) | `matched` / `base` | circular MSE ↓ | -0.018198 | 1.9644 / 1.9457 | 0.018696 [0.0056701, 0.031337] | opposite |
| `joint` (32) | `matched` / `detached` | state NRMSE ↓ | -0.013069 | 1.1024 / 1.1179 | -0.015497 [-0.029894, -0.0021313] | supports |
| `joint` (32) | `matched` / `detached` | circular MSE ↓ | -0.018198 | 1.9644 / 1.9457 | 0.018696 [0.0056701, 0.031337] | opposite |
| `joint` (32) | `matched` / `shuffled` | state NRMSE ↓ | -0.0062894 | 1.1024 / 1.1107 | -0.0083244 [-0.017291, -0.00023794] | supports |
| `joint` (32) | `matched` / `shuffled` | circular MSE ↓ | -0.0012666 | 1.9644 / 1.9447 | 0.019688 [0.0054343, 0.038755] | opposite |
| `joint` (32) | `matched` / `observable` | state NRMSE ↓ | -0.0068137 | 1.1024 / 1.1217 | -0.01927 [-0.033629, -0.0055062] | supports |
| `joint` (32) | `matched` / `observable` | circular MSE ↓ | -0.0062417 | 1.9644 / 1.9474 | 0.016963 [-0.0069182, 0.0423] | inconclusive |
| `joint` (32) | `reconstruct` / `base` | reconstruction ↓ | -0.0061401 | 0.18124 / 0.19378 | -0.012548 [-0.019471, -0.0056772] | supports |

## E · Chart and metric learning

[All confirmation endpoints](../metrics/confirm/review/means.csv) · [Paired seed differences](../metrics/confirm/review/paired.csv)

| Panel (n) | Method / comparator | Endpoint | Pilot Δ | Confirmation means | Confirmation Δ [95%] | Direction |
|---|---|---|---:|---:|---:|---|
| `id` (24) | `calibrated` / `metric` | relative metric error ↓ | -0.82198 | 0.028298 / 0.83196 | -0.80366 [-0.8376, -0.76548] | supports |
| `id_overlap` (24) | `metric` / `chart` | capped rollout ↓ | -0.1835 | 0.13959 / 0.32078 | -0.18118 [-0.24895, -0.12419] | supports |
| `id_overlap` (24) | `conformal` / `metric` | capped rollout ↓ | 0.014355 | 0.17965 / 0.13959 | 0.040053 [0.016095, 0.071457] | opposite |

## F · Composite derivations

[All confirmation endpoints](../search/confirm/review/means.csv) · [Paired seed differences](../search/confirm/review/paired.csv)

| Panel (n) | Method / comparator | Endpoint | Pilot Δ | Confirmation means | Confirmation Δ [95%] | Direction |
|---|---|---|---:|---:|---:|---|
| `compose` (32) | `rank` / `edit` | proof success ↑ | 0 | 1 / 1 | 0 [0, 0] | inconclusive |
| `compose` (32) | `beam_rank` / `beam_edit` | proof success ↑ | 0 | 1 / 1 | 0 [0, 0] | inconclusive |
| `compose` (32) | `value` / `edit` | proof success ↑ | 0 | 0.9 / 1 | -0.1 [-0.21266, -0.0125] | opposite |
| `compose` (32) | `beam_value` / `beam_edit` | proof success ↑ | 0 | 0.96875 / 1 | -0.03125 [-0.09375, 0] | inconclusive |

## F · Longer derivations

[All confirmation endpoints](../routes/confirm/review/means.csv) · [Paired seed differences](../routes/confirm/review/paired.csv)

| Panel (n) | Method / comparator | Endpoint | Pilot Δ | Confirmation means | Confirmation Δ [95%] | Direction |
|---|---|---|---:|---:|---:|---|
| `recurring` (3) | `rank` / `edit` | proof success ↑ | 0.5 | 0.41667 / 0.55556 | -0.13889 [-0.83333, 1] | inconclusive |
| `recurring` (3) | `rank` / `bag` | proof success ↑ | 0.41667 | 0.41667 / 0.61111 | -0.19444 [-0.58333, 0] | inconclusive |
| `recurring` (3) | `beam_rank` / `beam_edit` | proof success ↑ | 0.25 | 0.27778 / 0.13889 | 0.13889 [-0.33333, 0.7] | inconclusive |
| `recurring` (3) | `beam_rank` / `beam_bag` | proof success ↑ | -0.083333 | 0.27778 / 0.47222 | -0.19444 [-0.36667, 0] | inconclusive |
| `different` (8) | `rank` / `edit` | proof success ↑ | 0.041667 | 0.52083 / 0.52083 | 0 [-0.32083, 0.29167] | inconclusive |
| `different` (8) | `rank` / `bag` | proof success ↑ | 0.041667 | 0.52083 / 0.41667 | 0.10417 [-0.39583, 0.56667] | inconclusive |
| `different` (8) | `beam_rank` / `beam_edit` | proof success ↑ | -0.16667 | 0.0125 / 0.22917 | -0.21667 [-0.52083, 0] | inconclusive |
| `different` (8) | `beam_rank` / `beam_bag` | proof success ↑ | 0.020833 | 0.0125 / 0.083333 | -0.070833 [-0.25, 0.0375] | inconclusive |
