# Can a global reader distinguish repeated operators?

**Prospective A–B follow-up, `sites`.** Registered after the [pooled-head
bound](results/autonomy/programs/pooled.json) and [inactive-site diagnosis](results/autonomy/reach/consequences.json.gz).
Keep this study separate from the original 72 comparisons. It has a new
generator, new training seeds and eight primary contrasts. Neither this
study nor its control variants change the original samples or scores.

The original global head tied every occurrence of a given operator.
It could not express most answers even with an arbitrary decision table
for each input. A global representation might still support useful
decisions with occurrence-specific readout. A second question concerns
constant subexpressions. A redundant instruction can give the right
derivative despite a wrong plan. Can increasing the loss on these sites
improve exact decisions at the same exposure?

## New transfer groups

Construct pairs of real polynomials of the form

`H(k) op (x * G(x)**n)` and `H(x) op (x * G(k)**n)`.

Here `k` is a literal and `n` is 2 or 3. H and G are each a chain of two
or three binary operations with constant siblings except for one mandatory
variable sibling in G. Choose the side of every sibling. H and G end with
the same operator. Its occurrences need different rules in the first
partner. The original pooled readout must miss at least one of them.
The second partner exchanges exactly two leaves. Root expansion must
flip. Neither chain is assigned a special marker. Depth is at most six
edges and the total number of binary operators is seven through nine,
within the counts of existing training trees. The product adjacent to a
power of a compound expression was withheld from strict training.

Cross the outer operator and repeated operator in `+`, `-`, `*`. Sample
two independent pairs per stratum for pilot and six for confirmation.
For each partner use the anchor, one renamed version and one commuted
version. Keep these six expressions in the same group. Reject reuse of
the earlier canonical polynomials, derivative targets, masked layouts
and associative-commutative abstract trees, including the reach, proof,
route and height panels. Use the archived strict development data only
for training and validation. Freeze the ordered input and separate
reference hashes and verify the designs independently before fitting.
Do not select evaluation groups by success, numerical confidence or
verifier outcome. Keep the original grades, including any abstentions.

## Conditions and controls

Use the same six message rounds throughout. The first four conditions
have exactly the same trainable tensors and initialization. Each starts
with the PR #6 tree backbone. Its global summary combines the root and
a channelwise maximum, followed by a learned projection. The final
node projection receives a tanh of the following sum.

| Model | Encoder input | Readout before tanh |
|---|---|---|
| `global` | kind | kind + global |
| `indexed` | kind | kind + global + code |
| `ordered` | kind + code | kind + global + code |
| `context` | kind + code | kind + global + code + final local state |

For preorder position i starting at one, channel j from 1 to 32 is
+0.5 for even parity of the bits of `i & j` and −0.5 otherwise. The
six single-bit channels distinguish all 63 supported positions. Padding
gets zero. The code is fixed, supplies no role or answer and can break
commutation symmetry. The ordered encoder also distinguishes input
orders. No-code pooling is insensitive to commutation before readout,
which limits the indexed comparator. A per-position code removes the
same-logit constraint. It does not give an arbitrary decoder of the
whole expression.

Also fit the existing `pointer`, `upward` and `weighted`. The last two use
the same scalar upward recurrence at the same initialization. Only
`weighted` gives STOP labels four times the weight of other labels in
the rule cross entropy, dividing by the sum of class weights in the
batch. Address and edge losses stay fixed. Apply exactly the original
grammar and calculus library. Include the deterministic `exact` control.

## Budget, scoring and decision

For each seed use ten complete shuffled passes over the same 480 strict
examples in the same order for all seven models. Use 300 AdamW updates
at 0.002, batch 16, weight decay .01, gradient clip 1, FP32 on one CPU
thread. Retain the final weights. Use seeds 2101–2103 and 2111–2115 in
separate stages. One short smoke seed is excluded. Do not select an arm
or change objectives based on pilot performance. Bind all confirmation
cells to the completed pilot and commit their weight hashes before
inference. Reuse the existing lock, restart, verifier and paired-analysis
infrastructure. Keep at least 2 GiB free disk and the process memory
checks of the parent studies. This grid runs separately from the earlier
study and portable-weight catalog.

Every difference is first model minus comparator. Register **higher**
for each of the following eight effects.

| Model | Comparator | Endpoint |
|---|---|---|
| indexed | global | contrasting sites |
| ordered | indexed | contrasting sites |
| context | ordered | both plans, both verified answers |
| pointer | ordered | both plans, both verified answers |
| weighted | upward | inactive recall, both plans |

Within each expression consider all unordered pairs of binary nodes of
the same type that require distinct (expansion, rule) labels. A contrast
is correct only when **both** of those two-component decisions are
correct. The contrasting-sites score is the fraction correct over those
comparisons pooled over the two partner expressions for one view.
Inactive recall is the fraction of true STOP sites in both partners
correctly labeled STOP. Each denominator is positive by construction.
Both-plan and both-verified success require each partner to pass in
that view. Verification requires the independent coefficient check
and SENTINEL on the original domain. Also record active-site retention,
complete address, binding and rule success, individual grades, errors
and abstentions. All other differences are diagnostic.

Average the three dependent views first. Derive central 95% intervals
from 4,000 paired resamples of seeds and whole groups within the nine
strata. Support requires a strictly positive lower endpoint. Wholly
negative intervals oppose the direction. Report all eight without
multiplicity adjustment. Interpret blocked or saturated comparisons
as such. Preserve the first outputs and require a separate deterministic
rerun. These experiments examine placement and weighting of learned
decisions in one bounded syntax. No result establishes general reasoning
or discovery of a differentiation rule.
