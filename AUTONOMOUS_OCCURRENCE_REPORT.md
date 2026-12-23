# Does an address fix the pooled reader?

[Study protocol](AUTONOMOUS_OCCURRENCE_PROTOCOL.md) ·
[Eight primary effects and their seed differences](results/autonomy/sites/overview/primary.csv) ·
[All model scores](results/autonomy/sites/confirm/review/means.csv) ·
[Independent error calculation](AUTONOMOUS_OCCURRENCE_AUDIT.md) ·
[Reproduction](AUTONOMOUS_INTELLIGENCE_REPRODUCTION.md#repeat-the-separate-occurrence-study)

**Distinct addresses helped the reader tell some operators apart.** The
ordered global model still failed to verify both derivatives on any
pair. Adding the learned state of each occurrence raised verified-pair
success to 52.84%, with the same parameters, initial tensors and training
examples. Complete paired plans remained rare at 0.25%.

A smaller network passing a scalar dependency up the tree verified both
derivatives in every case. Extra weight on the STOP class raised its
paired plan score from 79.26% to 90.74%. All of that gain came from one
seed. The registered intervals included zero.

## Why another test?

On the [first withheld combination](AUTONOMOUS_INTELLIGENCE_REPORT.md#first-test-of-a-new-composition),
the local pointer achieved 99.375% verification. The pooled control achieved
zero. A repeated operator always received the same parent logits in that
control. A [capacity calculation](results/autonomy/programs/pooled.json)
showed that this alone limited the set of possible successes. A second
problem appeared at [greater depth](AUTONOMOUS_INTELLIGENCE_REPORT.md#does-the-reader-use-distant-information).
Extra instructions within constant subtrees could leave derivatives correct.

We [registered a new study](AUTONOMOUS_OCCURRENCE_PROTOCOL.md) after
seeing these problems. Its cases all require different decisions at two
same-kind operators. We then changed the readout so the operators could
receive different logits. The study also tested a fixed reweighting for
STOP, the class denoting an inactive subtree.

## One measured example

The [first scored view](results/autonomy/sites/explanation.json) for
pointer seed 2111 includes this expression.

```text
(5*((2*4)+4)) - (x*(((x+x)*4)**2))
```

The constant side equals 60. The variable side equals 64x³. The derivative
is −192x². The reader asked to differentiate both sides of the subtraction
and requested a derivative from the right factor of the first product.
That factor is constant. Its derivative is zero. Both extra instructions
preserve the result. A correct final answer alone cannot identify the
canonical shortest activity pattern.

## Design and controls

* The [independent audit](results/autonomy/sites/groups.json) checked
  18 pilot and 54 confirmation pairs. The latter comprise 108 distinct
  ordered sources, associative-commutative abstract shapes and derivative
  targets, 216 masked layouts and 324 expressions. Each pair has an
  anchor view, a renamed view and a commuted view. The six expressions
  within one pair form one resampling unit. Each of the nine outer and
  repeated operator combinations contributes six confirmation pairs.
* Each pair exchanges two leaves. No binary operator, total variable count,
  or literal inventory changes in the exchange. The target expansion at
  the root flips. The relevant depth is at most six, within the available
  communication radius. A rule's activity is defined by syntactic variable
  occurrence, including when terms cancel algebraically.
* The [address codes](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md#giving-a-pooled-reader-an-address)
  depend only on the input's preorder position. The global, indexed,
  ordered and context conditions each train all 9,799 parameters from
  identical initialization within each seed. The local pointer has 7,719
  parameters. The two upward arms share 7,675 trainable parameters and
  initial tensors within seed. The weighted condition multiplies the
  STOP class weight by four in rule cross entropy. The validation metric
  and predictions receive no class weights.
* All models trained on the same previously frozen 480 **development**
  problems for that stage, with no joined motif. The new evaluation
  groups and seeds are disjoint from earlier comparisons. Ten complete
  passes use identical ordered minibatch banks per seed. Each fit used
  300 CPU FP32 AdamW updates of 16 examples at .002, weight decay .01,
  gradient clipping at one and last-step evaluation. The
  [budget table](results/autonomy/sites/overview/budgets.csv) records
  124,800 structural labels in each pilot fit and 127,120 in each
  confirmation fit. The four outputs per binary site comprise an
  expansion decision, rule choice and two child flags.
* The parser supplies tree structure and the available operator types.
  The executor supplies calculus rules and exact arithmetic. The
  deterministic control reads full structure. No neural reader sees
  which two sites are being tested. The internal decisions are scored
  independently of the coefficient check and SENTINEL.

## Confirmation performance

The first column of scores gives the fraction of same-kind node pairs
with differing true decisions for which both expansion and rule predictions
were correct. Each comparison is made within one expression and pooled
over partners within a view. The last three columns require **both**
members of a swap pair to pass.

| Model | Contrasting sites | Inactive recall | Both roots | Both plans | Both verified |
|---|---:|---:|---:|---:|---:|
| Pooled | 0% | 0.37% | 8.15% | 0% | 0% |
| Indexed readout | 9.08% | 0.07% | 4.81% | 0% | 0% |
| Ordered encoder and readout | 9.74% | 0.08% | 7.04% | 0% | 0% |
| Ordered plus local state | 71.37% | 73.20% | 0.37% | 0.25% | 52.84% |
| Original pointer | 72.41% | 76.24% | 1.85% | 1.85% | 58.15% |
| Upward | 96.27% | 92.58% | 100% | 79.26% | 100% |
| Upward with STOP weight | 98.21% | 96.70% | 100% | 90.74% | 100% |
| Deterministic structure | 100% | 100% | 100% | 100% | 100% |

**All eight preregistered comparisons** are below. Values are percentage
points, first arm minus comparator. Intervals are central 95% percentiles
of 4,000 paired resamples of seeds and whole pairs within the nine
strata. Positive lower endpoints support the registered direction.
The contrasts share cases. No multiplicity adjustment was applied.

| Model minus comparator | Endpoint | Pilot Δ | Confirmation Δ | Confirmation interval | Direction |
|---|---|---:|---:|---:|---|
| Indexed − pooled | Contrasting sites | +7.51 | +9.08 | [6.87, 11.75] | Supported |
| Ordered − indexed | Contrasting sites | −0.44 | +0.67 | [−1.42, 2.82] | Inconclusive |
| Context − ordered | Both plans | +0.62 | +0.25 | [0, 0.86] | Inconclusive |
| Context − ordered | Both verified | +46.91 | +52.84 | [40.25, 64.69] | Supported |
| Pointer − ordered | Both plans | 0 | +1.85 | [0, 6.67] | Inconclusive |
| Pointer − ordered | Both verified | +61.11 | +58.15 | [42.59, 73.70] | Supported |
| Weighted − upward | Inactive recall | 0 | +4.12 | [0, 12.76] | Inconclusive |
| Weighted − upward | Both plans | 0 | +11.48 | [0, 35.58] | Inconclusive |

At seed 2111, weighting raised paired canonical success by 57.41 points.
At 2113, both arms scored 53.70%. The other three seeds were already at
100%. Both arms scored 100% on the pilot. The [seed rows](results/autonomy/sites/confirm/review/per_seed.csv)
and [pilot rows](results/autonomy/sites/pilot/review/per_seed.csv) give
the individual structural, binding, abstention and verification outcomes.
A stronger test would use more independent training seeds and new
training sets varying inactive subtree frequency.

## How an incorrect plan preserved a correct answer

We [specified a signed-error calculation](AUTONOMOUS_OCCURRENCE_AUDIT.md)
after reading those aggregate outcomes. It propagates each local
derivative residual through its ancestors. An independent dual-number
grid checks both the true derivative and the program's returned polynomial.
No scored program is replaced. [Raw counts and example witnesses](results/autonomy/sites/explanation.json)
and [first abstentions](results/autonomy/sites/abstentions.json) preserve
the cases. These are **dependent expression predictions** over the same
54 pairs, three views, two partners and five seeds. The deterministic
control contributes one pass.

| Reader | No answer | Incorrect derivative | Canonical | Only inactive changes | Changed active decisions, all local derivatives exact |
|---|---:|---:|---:|---:|---:|
| Pooled | 1,587 | 18 | 0 | 0 | 15 |
| Indexed | 1,562 | 42 | 1 | 0 | 15 |
| Ordered | 1,564 | 45 | 0 | 0 | 11 |
| Context | 420 | 46 | 652 | 3 | 499 |
| Pointer | 411 | 27 | 639 | 0 | 543 |
| Upward | 0 | 0 | 1,443 | 177 | 0 |
| Weighted | 0 | 0 | 1,539 | 81 | 0 |
| Deterministic | 0 | 0 | 324 | 0 | 0 |

All 543 noncanonical verified pointer predictions had zero local residual
at every site. Of these, 477 added an unnecessary root expansion. No
correct result required cancellation between nonzero terms or a path
blocking a nonzero local error. Both mechanisms are possible and
[tested separately](tests/test_autonomy_error_paths.py). This finding
concerns the decoded expressions in this small grammar. An abstention
has no derivative to decompose.

## Execution and limits

The [commit sequence](results/autonomy/sites/lineage.json) records
registration, implementation, data, pilots, confirmation, the diagnostic
and replay. The [first pass](results/autonomy/sites/overview/compute.csv)
included 56 sequential fits, 16,800 updates, 268,800 presentations and
14 deliberate restarts. Recorded CPU time was 100.59 seconds for updates,
7.33 for inference and 5.79 for analysis. Peak recorded process memory
was 342 MiB. The [second run](results/autonomy/sites/replay.json) took
159 seconds including generation on Linux with the installed wheel.
It matched all 168 checkpoint tensor digests, 112 complete checkpoint
files, 58 prediction digests and all 144 contrasts. It also reproduced
the grouped tables and error witnesses. This is same-code repeatability.

One occurrence code and one global summary do not cover all possible
global architectures. A decoder that can query stored node states
would change the information it can access. A useful next comparison
would hold the recurrence fixed and vary only which nodes can be read
back, then test semantic activity on genuinely canceling expressions.
No experiment here learned the calculus rules themselves.
