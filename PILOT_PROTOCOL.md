# Planned pilot comparisons

These are forward simulations and estimation tests with [fixed settings](configs/pilots.json).
No experimental measurements or waveforms are involved. The parameters below
are design choices, including the illustrative lifetime. The three independent
pilots use classical controls and require no learned weights.

## Bound Schwarzschild orbits

Use G=c=M=1 and the areal radius r. For timelike equatorial geodesics with
eccentricity e and dimensionless semilatus rectum p > 6+2e, integrate the
inverse radius u=1/r against azimuth, from periapsis to the following
periapsis. Compare the excess azimuth over 2π from DOP853 event location
against independent radial quadrature. Report energy errors and the impact
of solver tolerance. Compare with the leading weak-field approximation
6π/p at increasing p. Exclude circular orbits and the separatrix.

## Synthetic decay delays

Generate 256 samples of 2,048 accepted events, with independent exponential
delays selected by a finite time gate, and 8% uniform accidentals in the
accepted population. Digitize to 50 ns bins. Assume independent events, no
additional jitter, background slope, pileup, gain drift or dead time within
the gate. Keep only counts. Fit the lifetime by conditional multinomial
likelihood with the background fraction known. Compare against a fit
ignoring background and the sample mean of bin centers ignoring selection.
Check bin probabilities by direct numerical integration. Report bias, RMSE,
empirical coverage and width of nominal 95% likelihood-ratio intervals.
A fixed sample size carries no information about the decay rate's amplitude.

## Synthetic scintillator and photomultiplier waveforms

Use an ideal linear sensor with one normalized difference-of-exponentials
current pulse. Integrate over 2 ns digitizer bins, add a common unknown
pedestal and independent Gaussian readout noise. No clipping, discrete
photoelectron statistics, afterpulses or time walk. Fit a constant pedestal
and nonnegative charge by least squares for each allowed onset on the
digitizer grid. Compare timing and charge to truth and to a control supplied
the true onset. Generate from an analytic cumulative integral and fit using
a separate quadrature. Calibrate an upper residual threshold by the
one-based rank ceil(.99×400) on 399 independent clean traces. Test on
512 new clean traces and paired variants with sub-bin delays or an
unmodeled second pulse. Score the first pulse in all cases. A flag means
poor agreement with this template, with no inference about its cause.
