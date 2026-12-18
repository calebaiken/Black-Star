# Exploratory tests after the first transfer study

Inspection of the [first fitted weights](results/v05/training.json) showed
that all five multiplication units selected a and n. In four cases the
additive unit depended on a and b despite a high validation score. The
original token tagger also struggled when the symbol or order changed.
Those observations motivated the following interventions. They are separate
from the preregistered comparison and cannot improve its scores retroactively.

Freeze [480 probes](results/v05/followup_freeze.json) with degrees 16–21 and
48 base instances. Test paired syntax and parameter changes. Variants share
answers by design. Use only the original training and validation split for
fitting. No scoring the follow-up models on the original primary holdout.
Use all five original seeds. Report favorable and unfavorable results.

* Keep the arithmetic architecture, initial parameters, optimizer, shuffles,
  labels rule and updates fixed. Replace half of the presentations of each
  row by a sign change on a, on b, or independently on both with balanced
  exposure. Adjust the multiplication label when a changes. Compare the
  resulting weights and scalar errors to frozen original arithmetic modules.
  Fit a least-squares linear decrement on the original inputs to check
  identifiability. This control supplies the additive model family.
* Fit separate token-role readers with causal versus bidirectional attention,
  canonical training versus a rotation of three orders and three variable
  names. Use identical token counts, initialization, prompts per epoch,
  schedules and updates. The two directions differ in visible prompt
  context. Neither reader sees a derivative. Use deterministic span copying
  and the same format conventions as the original study.
* Score individual fields, complete parses and derivatives with exact versus
  learned arithmetic. Report held-out ordering, variable u, equal-width
  coefficients and constants, signed coefficients, four-digit magnitudes
  and four-digit offsets. Evaluate each transformation separately. The
  models are designed for a single variable and one nonconstant term.

## Correction before scoring

An oracle check before evaluating the follow-up fits caught 48 inconsistent
labels in the variable-only probes. The prompt renamed x to u, while the
inherited generator had printed y in the answer. The [original hash](results/v05/followup_freeze.json)
remains available. The [corrected hash](results/v05/followup_corrected.json)
changes only those answer symbols. A regression reconstructs the original
hash from the corrected records and checks all 480 derivatives independently.
Inputs, training, hyperparameters and the primary study are unchanged.
