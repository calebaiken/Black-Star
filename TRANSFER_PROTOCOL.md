# Transfer protocol before optimization

The [commitment](results/v05/partition_freeze.json), [generator](blackstar/generalization/dataset.py)
and [budgets](configs/generalization.json) precede the new models. A locally
generated 128-bit key determines final instances. Keep it out of training and
checkpoint selection, commit model and metric code before scoring and publish
the key with first results. Enforce exact ordered fingerprints. Synthetic test
keys may exercise the generator. Distribution, grammar and candidate pools
are public. This is procedural blinding. Keep failures in denominators and
identify follow-up experiments after inspecting final results.

## Questions and endpoints

1. Can answer-only learning extrapolate in degree? Report greedy exact match
   and independent symbolic agreement with the generated target on 36 **degree**
   examples per seed. Report the unseen interior degree **gap**, withheld
   **combination**, **coefficient** and **magnitude** separately. Exact order
   of decimal digits matters. No teacher forcing in answer evaluation.
2. Which operations block transfer? Score predicted variable, coefficient,
   degree, constant, joint parsing, multiplication, decrement, joint values,
   valid reconstruction and verified derivatives. Separate parse eligibility
   from all-record success. Check with bare source and domain before consulting
   labels for the hybrid. Report both coverage and success including abstention.
3. Does scheduling or supervision improve transfer? Compare paired changes from
   Small mixed on degree, combination and all 19 final groups. Track easy-bin
   forgetting as peak minus last greedy accuracy on fixed training probes,
   learning curves, exposure, actual predicted token counts, updates to a fixed
   90% training-probe threshold and time. Unreached thresholds remain censored.
4. Record per-seed values, means, sample standard deviations and paired
   differences. All five seeds use the same instances. Differences across these
   training seeds cannot quantify uncertainty across tasks. Avoid significance
   claims or selection of a best seed.

## Partitions

Train from scratch on `diff a*x**n+b` with integer a in 26–89, n drawn from
2,3,4,5,7,8,9,10,11 and b in 1–9. Three difficulty bins group consecutive
triples of that ordered degree list. For each degree a rotated shuffled
coefficient pool contributes 36 training, 4 validation and 24 reserved pairs.
Every coefficient appears in training. The derivative uses explicit `**1`
for a linear term. Targets come from independent exact coefficient arrays
with rational powers, termwise differentiation and descending printed order.

The 19 final groups contain 36 examples each. Six divide the reserved pairs
among familiar syntax, variable rename, new constant, reordering, commutation
and a rewritten product. Eight change a parameter regime including a gap at 6,
degrees 12–15, coefficients 90–99, magnitudes 401–800, negative or rational
coefficients and negative or fractional powers. Five use additional polynomial
terms, products, compositions, nesting and a new tree. Negative powers exclude
zero. Fractional powers require a positive independent variable. Other tasks
use real variables. No exact prompt, answer string, commutative input,
canonical input or canonical target can repeat across **any** primary rows.
Audit parameter reuse, structures and templates separately. Five additional
views of each combination instance deliberately reuse its derivative and are
excluded from every primary aggregate.

## Conditions and access to information

| ID | Route | Information supplied |
| --- | --- | --- |
| A | Original causal Nano decoder | Answer tokens |
| B | Rotary Nano | Answer tokens |
| C | Rotary with scalar heads | Answer tokens plus product and decremented degree losses at the separator |
| D | Rotary with extraction head | Answer tokens and supervised source-token roles |
| E | D's predicted fields, exact multiply and decrement | Arithmetic and formatter supplied |
| F | Exact structural parser, neural arithmetic | Supplied parsing and formatter |
| G | D's predicted fields, neural arithmetic | Learned fields and operations with supervised interfaces |
| H | Affine positive control | Exact parser and explicit product feature |
| I | Symbolic differentiation | External algebra system on the restricted grammar |
| J | Verification-gated candidates | Try D, G with NMU/NAU, E, then abstain |

F and G use each arithmetic variant. The primary modular comparison uses
NMU/NAU, with MLP and NALU ablations. Arithmetic takes only a, n, b and one.
NMU/NAU prespecifies multiplicative and additive paths. NALU learns a gate.
MLP uses affine layers and nonlinearities. Train on exact integer operation
labels. Report both raw errors and nearest-integer recovery. Integer decoding
is a limitation on rational outputs. No learned-only path receives a derivative,
product feature, gold length, parse label or oracle success at inference.
The formatter, role readout, model family and output representation are priors.

## Budgets and controls

Use final checkpoints for scoring. Each decoder receives 648 AdamW updates,
batch 18, 36 complete exposures per row, global gradient clipping and cosine
decay. Validate every 54 updates. Same-model runs start from identical weights.
Small has 12 blocks of nine whole difficulty-bin passes each. Mixed shuffles
three passes of each bin per block. Progressive uses four blocks per bin in
order. Replay starts with three easy blocks, four blocks of one easy plus
eight medium passes, four blocks of one easy, one medium and seven hard passes,
and one block of one easy and eight hard passes. Adaptive reallocates the
remaining passes by validation loss at block boundaries. Every curriculum
uses exactly 36 passes of each bin.

Compare answer-only mixed with structured arithmetic equations and with
intermediate field/value supervision appended after the answer terminator.
The extra labels cannot condition earlier causal predictions. Full suffixes
increase supervised tokens. Also run matched-token variants masking positions
while retaining every example and update, plus the partial answer mask alone.
Record which labels changed. For filtering compare a controlled stream with
canonical, commuted and same-length corrupted answers against verification
and replacement of failed proposals. Keep the unfiltered noisy control.
This tests synthetic proposal cleaning, without model self-training.

Use five paired seeds 17–21. Separate arithmetic models receive 2,160 updates
of 54 training examples with a cosine schedule. Record CPU wall time,
parameters, checkpoint and data fingerprints. Preserve the original Dynamics
splits and scores. Cross-family comparisons change priors and computational
budgets and cannot identify an architecture effect in isolation.
