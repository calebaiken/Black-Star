# When did physics guidance help?

**An accurate energy did not guarantee an accurate orbit.** In the harmonic
test at amplitude 1.25, about 99.4% of the data-only model's mean squared
state error came from the angular component. The balance penalty improved
amplitude accuracy, yet the extra phase error more than offset that gain.
The same penalty helped on the larger-radius gravity test. Loss type,
architecture, system and test distribution all mattered.

[Protocol](GUIDANCE_PROTOCOL.md) · [Configuration](configs/guidance.json) ·
[All fits and references](results/v05/guidance.json) ·
[Paired statistics](results/v05/guidance_comparisons.json) ·
[Gradient histories](results/v05/gradient_cosines.json.gz) ·
[Reproduction](REPRODUCIBILITY.md)

## Original oscillator comparison

We repeated the seven original 300-update conditions with seeds 7–11. All 21
overlapping fits recovered the [Dynamics scores and sparse diagnostics](results/constraints.json)
exactly. In these runs the combined losses include a symmetry penalty.
The five-seed differences below subtract the data-only score for the
same seed. The reported spread is the sample SD of paired differences.

| Legacy objective | Mean RMSE, first 3 | Mean RMSE, all 5 | Δ vs data, all 5 |
| --- | ---: | ---: | ---: |
| Data | 0.32264 | 0.31632 | — |
| Equation | 0.32301 | 0.31670 | +0.00038 ± 0.000003 |
| Conservation | 0.32481 | 0.31790 | +0.00158 ± 0.00158 |
| Symmetry | 0.33579 | 0.32835 | +0.01204 ± 0.00764 |
| All, fixed | 0.33428 | 0.32691 | +0.01060 ± 0.00565 |
| All, ramped | 0.32424 | 0.31415 | −0.00216 ± 0.00863 |
| All, adaptive | 0.33502 | 0.32682 | +0.01050 ± 0.00345 |

Adding two seeds reversed the ordering of the ramped and data-only means.
The spread is large relative to that difference. The original three-seed
negative finding stands for the runs it described.

## Matched six-system comparison

We trained 420 models on 9,600 one-step examples per fit. Within each
system and seed, all methods received the same batches. The eight loss
settings shared a width-24 residual network and initialization. The six
architecture alternatives used data loss and distinct structural priors.
All used 300 Adam updates. Structured models differ in parameters, derivative
cost and knowledge of kinematics or external drives. No validation-based
selection or hyperparameter sweep was used. All reported rollouts were finite.

Time step 0.1, unit mass and dimensionless coordinates. Each test has 32
phases. The five oscillator-like systems use initial amplitudes [0.5,1) for
training, 0.75 for interpolation and 1.25 for extrapolation. The Newtonian
relative-motion problem shifts semimajor axis from [1,1.5) to 1.75 at
eccentricity 0.1. A separate eccentricity test raises e to 0.32 at a=1.25.
Damping and forcing use signed work, from power −0.2v² and 0.3v cos(2t)
respectively. The signed balance diagnostic accumulates energy change minus
trapezoidal work before taking absolute error. For gravity angular momentum is
computed about the central origin in the inertial relative frame.

The primary endpoint is cumulative state RMSE over coordinates, phases and
free-rollout steps 1–64, averaged across seeds. The last three rows use
the true right-hand side. Compare methods **within** each column.

| Method | Harmonic | Duffing | Damped | Driven | Pendulum | Gravity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| data | 0.3163 | 1.3514 | 0.1102 | 0.2973 | 0.1201 | 0.3393 |
| equation | 0.3167 | 1.3494 | 0.1105 | 0.2977 | 0.1203 | 0.3376 |
| balance | 0.3179 | 1.3662 | 0.1105 | 0.2977 | 0.1212 | 0.3026 |
| combined | 0.3179 | 1.3643 | 0.1107 | 0.2979 | 0.1213 | 0.3061 |
| scaled | 0.3253 | 1.3725 | 0.1128 | 0.3026 | 0.1254 | 0.3450 |
| adaptive | 0.3335 | 1.4223 | 0.1161 | 0.3046 | 0.1338 | 0.3533 |
| grad_balance | 0.3219 | 1.3658 | 0.1117 | 0.2978 | 0.1239 | 0.3260 |
| projection | 0.3178 | 1.3642 | 0.1107 | 0.2979 | 0.1213 | 0.3061 |
| parity | 0.2613 | 1.1565 | 0.0876 | 0.2677 | 0.0886 | 0.3320 |
| neural_ode | 0.3286 | 1.3907 | 0.1124 | 0.3076 | 0.1286 | 0.3442 |
| force | 0.0709 | 0.3789 | 0.0245 | 0.0854 | 0.0363 | 1.3627 |
| hamiltonian | 0.3619 | 1.1851 | 0.0978 | 0.4522 | 0.2408 | 0.3459 |
| lagrangian | 0.1248 | 0.3452 | 0.0395 | 0.1729 | 0.0639 | 0.2099 |
| symplectic | 0.1392 | 0.3948 | 0.0427 | 0.1966 | 0.0810 | 0.1845 |
| euler | 0.186 | 2.11 | 0.117 | 0.191 | 0.169 | 0.121 |
| verlet | 0.00158 | 0.00975 | 0.0011 | 0.0016 | 0.00101 | 0.000815 |
| rk4 | 2.75e-06 | 7.53e-05 | 1.75e-06 | 2.83e-06 | 1.34e-06 | 1.47e-07 |

The equation uses the implicit midpoint defect. Balance compares predicted
energy change to applicable work. Combined uses both at 0.2 per term.
Scaled divides each defect by a characteristic scale before squaring.
Adaptive uses smoothed loss ratios. Gradient balancing uses gradient norm
ratios. Projection removes only the component of an auxiliary gradient
opposing the data gradient. See [objectives](blackstar/guidance/objectives.py)
and the [model card](MODEL_CARDS.md) for architecture assumptions.

| System | Combined minus data, seeds 7–11 | Mean ± SD |
| --- | --- | ---: |
| harmonic | -0.00005, +0.00211, +0.00351, +0.00003, +0.00220 | +0.00156 ± 0.00154 |
| duffing | +0.01846, +0.02743, +0.03509, +0.00049, -0.01692 | +0.01291 ± 0.02108 |
| damped | -0.00005, +0.00102, +0.00082, +0.00085, -0.00030 | +0.00047 ± 0.00060 |
| driven | +0.00081, -0.00106, -0.00074, +0.00034, +0.00337 | +0.00054 ± 0.00175 |
| pendulum | -0.00087, +0.00246, +0.00088, +0.00225, +0.00131 | +0.00121 ± 0.00133 |
| gravity | -0.03735, -0.03401, -0.05222, -0.03411, -0.00802 | -0.03314 ± 0.01592 |

The balance-only change on larger orbits was −0.03662 ± 0.01905 with lower
error in all five seeds. For higher eccentricity, data, balance and symplectic
errors were 0.7114, 0.6530 and 0.1963. In contrast, the central-force
network's errors on larger orbits were 0.134, 0.223, 0.913, 5.497 and 0.047.
The worst seed kept mean angular momentum error around 1.44×10⁻⁶ while
true energy error reached 19.51. Centrality constrains torque but leaves
the force law underdetermined.

### Horizon and interpolation checks

Each cell gives mean interpolation through step 64, extrapolation through
step 64 and extrapolation through step 192. The restricted Lagrangian
and symplectic models had lower mean primary errors than data-only in all
six systems. Longer rollouts reveal large absolute errors on several tasks.
Known-equation RK4 remained much more accurate.

| System | Data | Combined | Lagrangian | Symplectic |
| --- | ---: | ---: | ---: | ---: |
| harmonic | 0.0236 / 0.3163 / 0.8134 | 0.0231 / 0.3179 / 0.8163 | 0.0064 / 0.1248 / 0.3558 | 0.0067 / 0.1392 / 0.3950 |
| duffing | 0.1102 / 1.3514 / 1.3849 | 0.1100 / 1.3643 / 1.3918 | 0.0052 / 0.3452 / 0.9456 | 0.0090 / 0.3948 / 1.0669 |
| damped | 0.0462 / 0.1102 / 0.0816 | 0.0461 / 0.1107 / 0.0818 | 0.0046 / 0.0395 / 0.0269 | 0.0031 / 0.0427 / 0.0300 |
| driven | 0.0419 / 0.2973 / 0.7641 | 0.0419 / 0.2979 / 0.7666 | 0.0067 / 0.1729 / 0.4770 | 0.0055 / 0.1966 / 0.5335 |
| pendulum | 0.0120 / 0.1201 / 0.2939 | 0.0122 / 0.1213 / 0.2964 | 0.0032 / 0.0639 / 0.1791 | 0.0052 / 0.0810 / 0.2270 |
| gravity | 0.2833 / 0.3393 / 1.3522 | 0.2626 / 0.3061 / 1.1015 | 0.1380 / 0.2099 / 1.3082 | 0.1113 / 0.1845 / 1.2266 |

## Why did the harmonic penalty miss?

An [exploratory analysis](results/v05/phase.json) after the main scores
reloaded all 70 harmonic models. Write the predicted and true state vectors
as r u and A w where u and w are unit vectors. Their squared error per
coordinate decomposes exactly into

$$
\tfrac{1}{2}\lVert r u-A w\rVert^2 =
\tfrac{1}{2}(r-A)^2 + \tfrac{1}{2}rA\lVert u-w\rVert^2.
$$

The first term measures amplitude error. The second measures the angular
contribution to **state MSE**, weighted by both radii. It vanishes at a zero
radius. Its units are squared state units. Each decomposition was checked
against direct state error. The table uses A=1.25 and 64 steps. We average
MSE components and RMSE separately over seeds.

| Model | Radial MSE | Angular MSE | Energy MAE | State RMSE |
| --- | ---: | ---: | ---: | ---: |
| Data | 0.000599 | 0.099684 | 0.03472 | 0.31632 |
| Balance | 0.000534 | 0.100787 | 0.03272 | 0.31790 |
| Combined | 0.000547 | 0.100750 | 0.03316 | 0.31788 |
| Hamiltonian | 0.000048 | 0.130993 | 0.00959 | 0.36194 |
| Symplectic | 0.000068 | 0.019528 | 0.01059 | 0.13923 |
| Odd force with known velocity | 0.000022 | 0.005215 | 0.00604 | 0.07086 |

The balance-only angular increase of 0.001104 exceeded the radial reduction
of 0.000065. The learned Hamiltonian drift averaged 2.18×10⁻⁷, yet physical
energy drift was 0.00959 and state RMSE was worse than data-only.
A stationary prediction also conserves the energy exactly and has RMSE
1.239. The implicit midpoint rotation advances by 2 atan(h/2) instead of
h radians. It conserves amplitude but has RMSE 0.00275. Its discretization
bias alone is too small to explain the fitted models' errors.

At A=0.75 the combined objective slightly lowered both terms. At A=2, a
further exploratory extrapolation, symplectic and Lagrangian error rose to
1.983 and 1.685 versus 1.274 for data-only. Structural priors did not give
a uniform advantage. This analysis localizes the error in the trajectory.
It does not identify a unique optimization mechanism.

## Did gradient conflict predict degradation?

Each of the 455 runs recorded component cosines at all 300 updates before
projection. The compressed archive stores the series rounded to seven decimal
places. Raw traces include norms, objectives and effective weights in the run
directories. Zero-norm angles are undefined. On the new six systems, seven
auxiliary objectives × five seeds × six systems give 210 paired outcomes.
A conflict score averages the negative-cosine frequencies between data and
each active term. The target is log(RMSE with penalties / RMSE with data).
A positive value means degradation.

| Conflict window | Pooled Pearson | Pooled Spearman | Pearson after centering by system | Held-system RMSE | Held-system sign accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| First 100 updates | −0.044 | 0.187 | 0.083 | 0.05845 | 60.00% |
| All 300 updates | 0.165 | 0.352 | 0.127 | 0.05528 | 58.10% |
| Training-system mean only | — | — | — | 0.05592 | 68.10% |

Each prediction uses a linear fit on the other five systems. Early conflict
did worse than the constant model on both endpoints. All-step conflict
slightly reduced RMSE but still predicted the sign less often. Early
within-system Pearson correlations ranged from −0.096 for gravity to 0.505
for driven motion. Reused baselines, methods and seeds make rows dependent.
Treat these as descriptive tests of a proposed diagnostic. A larger panel
of distinct systems and a fresh prespecified prediction rule would be needed
for a reliable estimate. Projecting conflicts yielded little change relative
to the fixed combined loss.

## Reference accuracy

Training uses the analytic harmonic map or eight RK4 substeps per label,
rounded to float32. Separate NumPy right-hand sides and adaptive DOP853
checked 32 positions throughout each training stream. The largest label
difference was 1.69×10⁻⁷. Across all evaluation phases through time 19.2,
tightening relative/absolute tolerances from 10⁻¹⁰/10⁻¹² to 10⁻¹²/10⁻¹⁴
changed a coordinate by at most 1.42×10⁻⁸. Those comparisons measure
sensitivity to solver tolerances.

Even accurate labels have nonzero discrete defects. On harmonic labels
the RMS midpoint defect across seeds averaged 4.49×10⁻⁵. On driven labels
the work-balance RMS averaged 6.30×10⁻⁵. An exact continuous-time
trajectory need not minimize those discrete losses. All controls, one-step
scores, longer horizons, learned and physical energy changes and training
data hashes are retained in [the raw record](results/v05/guidance.json).
