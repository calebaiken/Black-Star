# Where does a wrong instruction stop affecting a derivative?

**Exploratory audit of the same cases.** The [occurrence comparison](AUTONOMOUS_OCCURRENCE_PROTOCOL.md)
gave 58.15% verified pairs yet only 1.85% canonical plan pairs for the
pointer. The two upward arms verified every pair despite some STOP
errors. The explanation below follows those aggregate results. It adds
no fitted models or primary hypotheses.

In the bounded polynomial language, consider one decoded program.
Gather the exact value \(u_i(x)\) and true derivative \(d_i(x)\) at
each occurrence i. Every legal instruction here is affine in the
**child derivatives** when the original operands are fixed.

\[
 \widehat d_i=b_i+\sum_{j\in children(i)}A_{ij}\widehat d_j,\qquad
 e_i=b_i+\sum_j A_{ij}d_j-d_i .
\]

An omitted edge has coefficient zero. For a product the edge
coefficient is the value of the other factor. For subtraction the
right coefficient has a negative sign. A chain expansion propagates
the derivative with coefficient \(n u^{n-1}\). A direct power uses
this quantity as the intercept. STOP contributes neither slope nor
intercept. Leaf derivatives are exact.

Subtract the true derivative and substitute recursively. Each node
has a unique path from the root, so the final signed error is

\[
 \widehat d_1-d_1 =
 \sum_i \left(\prod_{(p,j)\text{ on path to }i} A_{pj}\right)e_i .
\]

Check the identity with exact integer arithmetic and independent
dual-number derivatives at each of the 27 distinct points in the
bounded audit. In these real pairs there are at most three variable
leaves before expansion, one power of degree two or three and at most
nine binary nodes. H is affine in its argument. G has degree at most
two. The input and the path products including their residuals have
degree at most eight. Rendered answers have degree at most 24. The
grid therefore determines zero polynomials for this use. Membership in
the grammar, label integrity and source, target and answer agreement
are prerequisites. No free input is executed.

Count individual, dependent expression predictions by arm, stage and
seed. Keep the original verification and abstention denominators.
Separate the following mutually exclusive cases in order.

1. No answer. Retain its original status.
2. A nonzero final difference.
3. The entire canonical plan.
4. A different plan with zero local error everywhere. Subdivide into
   changes only on inactive nodes and changes reaching active nodes.
5. Nonzero local errors with every path-weighted term zero.
6. Cancellation between nonzero path-weighted terms.

Also count root expansion errors among the equivalent predictions,
distinguishing omissions from insertions. Preserve the first example
of each observed category per arm for inspection. Validate the
diagnostic itself on an incorrect derivative, a redundant edge into a
constant, a dead path and two opposite local mistakes. Compare the
recount with the locked per-seed metrics and a second run. These counts
are descriptions of recorded behavior. They cannot change which
plans were marked correct or resolve an unsupported verifier response.
