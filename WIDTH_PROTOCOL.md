# Can a reader distinguish operands without a digit-width shortcut?

This is a post-study experiment motivated by [failure on equal widths](GENERALIZATION.md).
It has a separate [commitment](results/v05/width_freeze.json) and
[configuration](configs/operand_width.json). Keep the instance key local
until the training and evaluation code and all checkpoint hashes have been
committed. No new fits use final or follow-up prompts for training. The
held-out grammar and pools are public. We will publish the first scores,
including failures, without selecting among seeds.

### Matched interventions

Reuse the bidirectional varied reader and its five last checkpoints
from the follow-up. Train five alternatives with the same starting weights
within seed 17–21, shuffled base indices, optimizer, 648 updates of 18,
three training orders, x/t/y, 36 passes and total 142,560 role targets.
Every reader has the same architecture. The three training distributions
are crossed with raw digits versus all digit IDs replaced by the same
zero token. Fixed readout copies the original input using predicted tags.
Masking supplies a digit class and preserves length. It provides no number's
role, value or derivative. All models use role labels only.

- **Fixed** uses the two-digit coefficient A and one-digit offset B in
  each base row. The raw version is the frozen historical control.
- **Exchange** swaps A and B on half the presentations of every row. This
  removes the association between digit width and role while keeping each
  sequence length fixed.
- **Crossed** uses four types equally often. They are (A,B), (B,A),
  (A,A′) and (B,B′), with primes from the next training row of the same
  degree in cyclic order. This introduces equal-width examples and changes
  the distribution of prompt lengths. The aggregate digit multiset in each
  role matches Exchange. Individual text and batch token counts can differ.

Training samples cycle with period 36 per base row. The nine syntax choices
and four operand choices use coprime periods. Check total counts, initial
weights, restored validation and training fingerprints. Keep the original
validation rows, using digit masking in masked conditions. Score final
weights. Retain all paired measurements and paired differences.

### Held-out design and analysis

Draw eight base instances at each of degrees 22, 23, 24. Cross coefficient
and offset lengths 1–3 with four orders (canonical, offset first, coefficient
last in the term, or both changes) and two variables (x, unseen z). Within
width and degree use distinct values and a random nonzero cyclic shift
between operands. Matched views share values. Even the one-digit pool
has all eight possible values, so procedural blinding protects pairing
and sampled instances only. **1,728 prompts, 144 printed targets and 72
canonical targets**. All variables are real. Verify labels by independent
symbolic differentiation. Test disjointness from public development, primary
test and previous probe inputs and canonical derivatives.

Primary endpoint is joint recovery of a,n,b and variable for the
offset-first, two-digit/two-digit view with x, 24 cases per seed. Compare
Exchange minus Fixed and Crossed minus Exchange. Also report individual
fields, complete parsing, performance under digit masking, unfamiliar order
and symbol, shifts to three digits, exact-arithmetic derivatives and the
frozen original NMU/NAU on each reader's extracted fields. Score derivative
functions with the independent bounded grader. No fallback parser for
missing fields. Every missing prediction counts as a failure. Use
per-seed values, mean, sample SD and paired changes. Repeated views are
not independent tasks. Improvements could reflect prompt length, varied
training examples or role recovery. This design does not isolate a single
causal mechanism or establish general parsing.
