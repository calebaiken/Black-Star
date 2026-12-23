# Mechanism checks after the first pilots

## Mathematical errors after the programs pilot

**Exploratory, same groups.** The three pilot fits made extra selections
on a subtraction whose left child was itself a constant expression.
They agreed on the two operand flags. This observation motivated the
following analysis, recorded after freezing all five confirmation
fits and before inspecting confirmation predictions or scores.

On the original zero-dose pointer, classify every site error by rule,
root versus descendant, operand dependence and whether the entire
inactive operand is a literal or a compound expression. Count
insertions and omissions separately. Compare the frequency of whole
program errors on product–chain groups with and without an outer
subtraction from a compound constant. Report denominators, the number
of independent tree groups and all five seeds. Count how often supplying
the correct expansion flags after inference would repair the failed
verified result. Report the other panels separately. Do not count the
same tree again for changes of literals, variable names or factor order.
These diagnostics cannot change the registered endpoints or the
original training grid. A further intervention needs fresh held-out
groups.
## A–B follow-up · Can a remote variable change the root decision?

**New prospective study, `reach`.** The first confirmation put local
readers near ceiling. Its remaining zero-dose address errors all arose
at a subtraction with a compound, variable-free left side. Correcting
the address alone repaired them. This motivates a transfer test where
the correct root decision changes and the inventory of symbols does
not. The original scores, including unsupported derivative checks,
remain fixed. No cases in this study are added to that denominator.

### Questions and commitments

* Can an explicit learned dependency state improve the decision at
  compound subtractions? Does it change end-to-end verified success?
* Does increasing the number of message-passing rounds actually teach
  the pointer to use distant information? More rounds make some decisions
  possible but cannot guarantee them.
* Can a purely syntactic consistency check on **predicted** bindings
  resolve errors without access to true labels? This is a supplied
  constraint, reported only as a diagnostic.

Give each test group two anchor expressions obtained by exchanging
one constant leaf in the left subtree with a variable leaf in the right
subtree. The right side always depends on the variable and contains the
held-out power/product motif. Only the second left subtree depends on
the variable. Keep identical operators, topology, leaf counts and literal
multisets. The root should go from inactive to active for expansion.
The **shallow** panel uses subtraction from a compound left expression.
The **distant** panel uses subtraction with both exchanged leaves exactly
seven edges from the root. The **sum** panel changes the enclosing
operation to addition. Use paired renamings and commutations. Never
count views, partners or redrawn numeric values as independent trees.
Reject previous canonical source/target, masked layout and AC shape
overlap, including the programs and search studies in this branch.

Train only on the strict source training cases of the corresponding
programs stage. These are declared development data. Use no earlier
evaluation cases as training or validation examples. Train from scratch
with fresh seeds and fresh paired batch permutations. All methods get
the same inputs and local labels. Use 300 updates, batch 16, constant
lr 0.002, one CPU thread, float32, final update, matched exposure
and the common fit-seal and replay rules. Retain all cells. Compare
the original local graph pointer at 6 and 10 rounds with a small
bottom-up network at the same two depths. Within architecture pair
initial weights. Also evaluate the supplied structural parser and
one consistency intervention per fit. The latter replaces the expansion
bit on binary sums, differences and products with the conjunction of
predicted child dependency bits. It cannot see whether a variable
actually occurs, and it leaves powers untouched.

### Architectural boundary and primary comparisons

At step zero a node state sees only its kind. With r local rounds,
the root state can depend only on kind labels at distance ≤r. This
follows by induction since messages traverse at most one edge per
round. A root-local classifier without global summaries or teacher
information must therefore return the same decision on the two
distant partners at six rounds. That limits mean root accuracy there
to 50% and strict pair accuracy to zero. The two answers may still
have different bindings or accidental derivative successes. Longer
receptive fields do not imply that information is learned or used.

The new reader learns an upward scalar dependency per occurrence.
The decision at round r uses the current kind, immediate child kinds
and aggregated predicted child dependencies from round r−1. Child
bindings read the corresponding child states at round r. Use the same
three supervised losses as the original pointer. No symbolic
dependency bit, selected site or rule label enters the input.
The upward direction and scalar channel are supplied architectural
choices. Both architectures use the existing exact syntax and
calculus executor.

Compare bottom-up 6 to pointer 6 on shallow pairs, pointer 10 to pointer
6 on distant pairs, bottom-up 10 to bottom-up 6 on distant pairs and
bottom-up 10 to pointer 10 on distant pairs. For each, predict higher
**both roots correct** and **both derivatives verified**, computed
per matched view, then averaged within each pair. Use the common
4,000-draw paired seed and whole-pair intervals. Report whole-program
pair accuracy, per-expression accuracy, over-selection, missed sites,
unresolved cases, consistency interventions and sum controls separately.
A better root decision alone does not establish compositional execution.
Keep the blind-spot checks exact and preserve failures, even if none
of the directional hypotheses is supported. Freeze generator, audit,
seeds, all samples and executable scoring before fitting.
