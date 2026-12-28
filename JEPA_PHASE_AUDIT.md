# Can we recover the phase from a frozen encoder?

**Exploratory follow-up.** This plan was written after seeing the
[registered results](JEPA_REPORT.md), including the H1 direction-probe
drop and H2 amplitude attenuation, and before calculating the diagnostics
below. It reuses released inputs. It supplies no new confirmation evidence
and changes no decision, fit, predictor or physical objective.

Use all seven arms and five final seeds at 300 updates of the harmonic
study. Check the original locks, weights and predictions. Use every ID
and shifted panel, with particular attention to the original H1 scale
and H2/H3 joint panels. Record per-seed results. No refitting, hyperparameter
choice, extra inputs to a forecast or new split.

## H1 and H3 · what is invertible?

An affine readout can fail even on a one-to-one representation. For the
**raw online** hidden code of these two models let

    x = (Q,P) for H1, or (I,κ) for H3
    y = tanh(W₁ x + b₁)
    z = tanh(W₂ y + b₂).

The affine matrices are 24×2 and 24×24. Treat the stored finite weights
as exact dyadic rationals and tanh as a real function. Check column
independence without a numerical rank tolerance. Clear denominators
with a positive common power of two for each matrix. Test that the
determinant of the first integer Gram matrix and the determinant of the
second integer matrix are nonzero using exact integer arithmetic.
Record the scale and digest of each signed integer determinant. A nonzero
Gram determinant certifies independence because vᵀWᵀWv = ‖Wv‖².

Under these conditions both affine maps are injective, and componentwise
tanh is strictly increasing on finite reals. For z in the image,

    y = W₂⁻¹ (atanh(z) − b₂)
    x = W₁⁺ (atanh(y) − b₁).

The plus sign denotes a left pseudoinverse. Apply this inverse numerically
to the archived starting codes using FP64 linear solves. Use no new
learned parameters. Report condition numbers, unresolved counts and
maximum coordinate error. Reject saturation at either inverse tanh
boundary without clipping. If a rank test fails, withhold the certificate.
For H1 report the recovered phase chord and quadrant on nonzero radii.
For H3 exhibit opposite nonzero states with identical (I,κ) and identical
code. Recovering action cannot recover direction.

The rank argument concerns the real map given the stored coefficients.
It makes no claim about equality of distinct floating-point outputs,
global conditioning, a normalized target, the information an optimizer
can use, or a learned inverse. The underlying physical input must be
distinguished from the two coordinates **presented** to the encoder.

## H2 · where do observable errors appear?

The encoder ends with a dimension-reducing affine layer. The preceding
proof does not apply. Compare the frozen COSMOS free rollout to an
offline reconstruction of each true state using the same encoder and
decoder. Supply the observed κ to both, fixed at the initial value.
Only the latter diagnostic sees the current reference. Keep it out of
the free rollout. It would be invalid as an inference method.

For each noninitial time let y be true (Q,P), f the archived observable
forecast and r the corresponding coordinates of D(E(y,κ)). Write
a = r − y and b = f − r. Over the first 1, 8 and 192 steps record

    Σ‖f − y‖² / S = Σ‖a‖² / S + Σ‖b‖² / S + 2Σa·b / S
    S = Σ‖y‖².

The first term measures reconstruction. The second compares two decoded
paths, one freely propagated and one re-encoded. The cross term can be
negative. These are neither independent nor causal contributions. Report
root errors too. Use the registered observable coordinates throughout.
Check numerical step sensitivity by re-running each frozen model from
its original input with two RK4 substeps of 0.05 per output interval.
Report the normalized RMS discrepancy from the 0.1-step path. Step
halving alone does not bound the error relative to exact flow.

Average trajectory statistics within the four phase views of each
group. For the H2 joint panel report descriptive B−A differences for
these terms using the original crossed 4,000 draws over seeds and orbits
within κ. Keep every horizon and the signed cross term. Intervals use
five seeds on already examined groups with no multiplicity correction.
They cannot select models or change the original gate.
