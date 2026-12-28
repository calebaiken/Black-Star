# Confirmation results by registered question

[Research report](../../JEPA_REPORT.md) · [Full precision](overview/contrasts.csv) · [Paired seed differences](overview/paired.csv) · [Timing](overview/overhead.csv)

All comparisons subtract the named control from B. Lower favors B on H and T. Higher favors B on X. Each table gives the two means, signed paired difference, sample SD of the five paired seed differences and a descriptive 95% crossed interval. Values are rounded to five significant digits. Gaps below printed precision can have nonzero intervals.

A is the original fit. B is joint JEPA. C predicts a fixed observation code. D detaches the context. E shuffles targets. Stop uses the current encoder. Short trains the first target only. The CPU prefix uses frozen pilot timings. Use the four full-update comparisons and the B−A prefix on the main metric together. Other outcomes are reported separately. The intervals condition on these panels with no multiplicity adjustment.

## H1 · harmonic

Panel **scale** · λ 0.05 · **0/5** required intervals favor B · [Per-seed data](harmonic/confirm/evaluation/per_seed.csv)

| Endpoint | Control | Budget | B | Control mean | Δ | Paired SD | Interval | Favors B |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| state NRMSE | A | 300 | 1.4863 | 1.4666 | 0.01962 | 0.021486 | [0.001869, 0.038213] | No |
| state NRMSE | D | 300 | 1.4863 | 1.4666 | 0.01962 | 0.021486 | [0.001869, 0.038213] | No |
| state NRMSE | C | 300 | 1.4863 | 1.4636 | 0.022626 | 0.018308 | [0.008181, 0.037969] | No |
| state NRMSE | E | 300 | 1.4863 | 1.4138 | 0.072506 | 0.052139 | [0.028718, 0.11567] | No |
| state NRMSE | A | prefix | 1.4813 | 1.4666 | 0.014627 | 0.027885 | [-0.010898, 0.039961] | No |
| absolute drift | A | 300 | 4.2769 | 3.9248 | 0.35212 | 0.2175 | [0.22978, 0.54774] | No |
| circular MSE | A | 300 | 2.4309 | 2.3874 | 0.043516 | 0.070669 | [-0.017543, 0.10287] | No |
| probe phase chord | A | 300 | 1.0856 | 0.33462 | 0.75096 | 0.54379 | [0.27138, 1.1162] | No |
| true energy drift | A | 300 | 0.28031 | 0.26126 | 0.01905 | 0.038068 | [-0.010041, 0.04783] | No |

**State NRMSE by seed**

| Seed | A | B | C | D | E | Stop | Short | B − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1011 | 1.4225 | 1.4501 | 1.4439 | 1.4225 | 1.3629 | 1.345 | 1.4314 | 0.027596 |
| 1012 | 1.5116 | 1.4995 | 1.4532 | 1.5116 | 1.4086 | 1.4989 | 1.4927 | -0.012153 |
| 1013 | 1.5277 | 1.5484 | 1.5158 | 1.5277 | 1.5546 | 1.5715 | 1.5416 | 0.020642 |
| 1014 | 1.4314 | 1.4464 | 1.4439 | 1.4314 | 1.3903 | 1.4653 | 1.4616 | 0.014987 |
| 1015 | 1.44 | 1.487 | 1.4614 | 1.44 | 1.3524 | 1.493 | 1.4826 | 0.047025 |

**Timing and targets**

* For B at 300 and A at 300 updates, the geometric mean CPU ratio was 1.588× [1.476, 1.708].
* For B at 149 and A at 300 updates, the geometric mean CPU ratio was 0.781× [0.720, 0.848].
* At the last registered target, mean skill over persistence was 0.6012 for B and 0.6145 for D. B improved this skill on 2 of 5 seeds. Both skill and the primary outcome improved on 1 of 5 seeds.
* B has 1,546 trainable parameters. Each fit used 4,800 presentations and 14,400 auxiliary targets.

## H2 · flow

Panel **joint** · λ 0.05 · **0/5** required intervals favor B · [Per-seed data](harmonic/confirm/evaluation/per_seed.csv)

| Endpoint | Control | Budget | B | Control mean | Δ | Paired SD | Interval | Favors B |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| state NRMSE | A | 300 | 1.1131 | 1.1135 | -0.00031942 | 0.025274 | [-0.020643, 0.018888] | No |
| state NRMSE | D | 300 | 1.1131 | 1.1135 | -0.00031942 | 0.025274 | [-0.020643, 0.018888] | No |
| state NRMSE | C | 300 | 1.1131 | 1.1005 | 0.012639 | 0.037207 | [-0.019183, 0.036958] | No |
| state NRMSE | E | 300 | 1.1131 | 1.1182 | -0.0050511 | 0.019995 | [-0.019928, 0.012492] | No |
| state NRMSE | A | prefix | 1.1082 | 1.1135 | -0.0052933 | 0.045732 | [-0.045831, 0.023201] | No |
| absolute drift | A | 300 | — | — | — | — | 29 missing seed–group pairs | No |
| circular MSE | A | 300 | 1.9821 | 2.0236 | -0.041504 | 0.055429 | [-0.087835, 0.00080021] | No |
| probe frequency MAE | A | 300 | 0.093864 | 0.096505 | -0.0026408 | 0.012235 | [-0.011727, 0.0068383] | No |
| probe phase chord | A | 300 | 0.0042355 | 0.0040081 | 0.00022742 | 0.0016644 | [-0.00091964, 0.0017122] | No |
| true energy drift | A | 300 | 1.9468 | 1.9581 | -0.011235 | 0.17943 | [-0.1512, 0.12413] | No |

**State NRMSE by seed**

| Seed | A | B | C | D | E | Stop | Short | B − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1011 | 1.0737 | 1.1034 | 1.0683 | 1.0737 | 1.0773 | 1.1124 | 1.0935 | 0.029726 |
| 1012 | 1.1843 | 1.1504 | 1.1988 | 1.1843 | 1.1627 | 1.1727 | 1.1509 | -0.033854 |
| 1013 | 1.1346 | 1.1169 | 1.1148 | 1.1346 | 1.1459 | 1.1229 | 1.1201 | -0.017671 |
| 1014 | 1.0933 | 1.1012 | 1.0645 | 1.0933 | 1.1053 | 1.0814 | 1.1176 | 0.007918 |
| 1015 | 1.0814 | 1.0937 | 1.0561 | 1.0814 | 1.0996 | 1.1034 | 1.0712 | 0.012284 |

**Timing and targets**

* For B at 300 and A at 300 updates, the geometric mean CPU ratio was 1.192× [1.116, 1.276].
* For B at 265 and A at 300 updates, the geometric mean CPU ratio was 1.051× [0.983, 1.123].
* At the last registered target, mean skill over persistence was 0.5839 for B and 0.5882 for D. B improved this skill on 2 of 5 seeds. Both skill and the primary outcome improved on 2 of 5 seeds.
* B has 1,787 trainable parameters. Each fit used 4,800 presentations and 14,400 auxiliary targets.

## H3 · rate

Panel **joint** · λ 0.001 · **2/5** required intervals favor B · [Per-seed data](harmonic/confirm/evaluation/per_seed.csv)

| Endpoint | Control | Budget | B | Control mean | Δ | Paired SD | Interval | Favors B |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| state NRMSE | A | 300 | 1.4324 | 1.4324 | 4.0892e-05 | 0.00014319 | [-3.9186e-05, 0.00017564] | No |
| state NRMSE | D | 300 | 1.4324 | 1.4324 | 4.0892e-05 | 0.00014319 | [-3.9186e-05, 0.00017564] | No |
| state NRMSE | C | 300 | 1.4324 | 1.4324 | -3.661e-06 | 0.00014872 | [-0.00012436, 0.00011572] | No |
| state NRMSE | E | 300 | 1.4324 | 1.4324 | -2.3418e-05 | 2.8108e-05 | [-4.9961e-05, -2.646e-07] | Yes |
| state NRMSE | A | prefix | 1.4251 | 1.4324 | -0.0073011 | 0.0072743 | [-0.015014, -0.0012151] | Yes |
| absolute drift | A | 300 | 18.108 | 18.108 | -0.00039103 | 0.0025035 | [-0.0025452, 0.0011965] | No |
| circular MSE | A | 300 | 2.0563 | 2.0562 | 0.00011732 | 0.00041166 | [-0.00011384, 0.00050247] | No |
| probe frequency MAE | A | 300 | 0.059236 | 0.059392 | -0.00015555 | 0.00063021 | [-0.00066038, 0.0003156] | No |
| probe phase chord | A | 300 | 4 | 4 | 0 | 0 | [0, 0] | No |
| rate error | A | 300 | 0.9431 | 0.94312 | -2.0366e-05 | 0.00013039 | [-0.00013256, 6.2316e-05] | No |
| true energy drift | A | 300 | 1.0516e-14 | 9.3519e-15 | 1.1644e-15 | 1.0948e-15 | [-3.9111e-16, 2.8906e-15] | No |

**State NRMSE by seed**

| Seed | A | B | C | D | E | Stop | Short | B − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1011 | 1.4062 | 1.4061 | 1.4062 | 1.4062 | 1.4062 | 1.4061 | 1.4061 | -3.3743e-06 |
| 1012 | 1.4096 | 1.4096 | 1.4095 | 1.4096 | 1.4096 | 1.4096 | 1.4096 | -9.4384e-06 |
| 1013 | 1.47 | 1.4699 | 1.4701 | 1.47 | 1.47 | 1.47 | 1.4699 | -5.6721e-05 |
| 1014 | 1.4106 | 1.4106 | 1.4107 | 1.4106 | 1.4106 | 1.4106 | 1.4106 | -2.0353e-05 |
| 1015 | 1.4655 | 1.4658 | 1.4656 | 1.4655 | 1.4658 | 1.4658 | 1.4657 | 0.00029434 |

**Timing and targets**

* For B at 300 and A at 300 updates, the geometric mean CPU ratio was 1.772× [1.698, 1.814].
* For B at 179 and A at 300 updates, the geometric mean CPU ratio was 1.061× [1.024, 1.099].
* Persistence error is below the specified minimum. No skill ratio is defined.
* B has 1,521 trainable parameters. Each fit used 4,800 presentations and 19,200 auxiliary targets.

## T1 · duffing

Panel **scale** · λ 0.001 · **0/5** required intervals favor B · [Per-seed data](transfer/confirm/evaluation/per_seed.csv)

| Endpoint | Control | Budget | B | Control mean | Δ | Paired SD | Interval | Favors B |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| state NRMSE | A | 300 | 0.44519 | 0.4458 | -0.0006124 | 0.003817 | [-0.0036649, 0.0022591] | No |
| state NRMSE | D | 300 | 0.44519 | 0.4458 | -0.0006124 | 0.003817 | [-0.0036649, 0.0022591] | No |
| state NRMSE | C | 300 | 0.44519 | 0.44593 | -0.0007418 | 0.0031777 | [-0.0030844, 0.0017891] | No |
| state NRMSE | E | 300 | 0.44519 | 0.44521 | -1.8878e-05 | 0.00053908 | [-0.00049604, 0.0003635] | No |
| state NRMSE | A | prefix | 0.86713 | 0.4458 | 0.42133 | 0.046037 | [0.38126, 0.45524] | No |
| absolute drift | A | 300 | 0.7446 | 0.74581 | -0.001216 | 0.0069233 | [-0.0068829, 0.0039135] | No |
| circular MSE | A | 300 | 0.24643 | 0.24726 | -0.00083094 | 0.0041249 | [-0.0042021, 0.0022212] | No |
| true energy drift | A | 300 | 0.10658 | 0.10669 | -0.00010512 | 0.00034461 | [-0.00040142, 0.00015099] | No |

**State NRMSE by seed**

| Seed | A | B | C | D | E | Stop | Short | B − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1111 | 0.45052 | 0.45348 | 0.44943 | 0.45052 | 0.45341 | 0.45318 | 0.45335 | 0.0029604 |
| 1112 | 0.40333 | 0.40659 | 0.40702 | 0.40333 | 0.40655 | 0.407 | 0.40647 | 0.0032572 |
| 1113 | 0.43614 | 0.43197 | 0.43489 | 0.43614 | 0.43184 | 0.43322 | 0.43153 | -0.0041684 |
| 1114 | 0.55861 | 0.55378 | 0.55801 | 0.55861 | 0.55321 | 0.55406 | 0.55351 | -0.0048295 |
| 1115 | 0.38041 | 0.38013 | 0.3803 | 0.38041 | 0.38103 | 0.38082 | 0.38015 | -0.00028173 |

**Timing and targets**

* For B at 300 and A at 300 updates, the geometric mean CPU ratio was 1.783× [1.630, 1.950].
* For B at 155 and A at 300 updates, the geometric mean CPU ratio was 0.928× [0.845, 1.020].
* At the last registered target, mean skill over persistence was 0.3906 for B and 0.3771 for D. B improved this skill on 4 of 5 seeds. Both skill and the primary outcome improved on 3 of 5 seeds.
* B has 1,514 trainable parameters. Each fit used 4,800 presentations and 14,400 auxiliary targets.

## T2 · damped

Panel **scale** · λ 0.01 · **0/5** required intervals favor B · [Per-seed data](transfer/confirm/evaluation/per_seed.csv)

| Endpoint | Control | Budget | B | Control mean | Δ | Paired SD | Interval | Favors B |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| state NRMSE | A | 300 | 0.64013 | 0.62503 | 0.015093 | 0.020581 | [-0.0017188, 0.030788] | No |
| state NRMSE | D | 300 | 0.64013 | 0.62503 | 0.015093 | 0.020581 | [-0.0017188, 0.030788] | No |
| state NRMSE | C | 300 | 0.64013 | 0.61578 | 0.024344 | 0.030119 | [-0.00044559, 0.046074] | No |
| state NRMSE | E | 300 | 0.64013 | 0.587 | 0.053126 | 0.024588 | [0.034432, 0.0746] | No |
| state NRMSE | A | prefix | 0.68478 | 0.62503 | 0.059745 | 0.066809 | [0.0091237, 0.10859] | No |
| absolute drift | A | 300 | 0.49176 | 0.48413 | 0.0076268 | 0.045597 | [-0.029911, 0.041772] | No |
| circular MSE | A | 300 | 0.57689 | 0.55065 | 0.026236 | 0.03973 | [-0.0051382, 0.057408] | No |
| work balance MAE | A | 300 | 0.10935 | 0.10681 | 0.0025375 | 0.016604 | [-0.010386, 0.015053] | No |

**State NRMSE by seed**

| Seed | A | B | C | D | E | Stop | Short | B − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1111 | 0.60075 | 0.60911 | 0.63199 | 0.60075 | 0.55818 | 0.61583 | 0.60751 | 0.0083578 |
| 1112 | 0.61854 | 0.60398 | 0.58132 | 0.61854 | 0.58087 | 0.62286 | 0.60981 | -0.014554 |
| 1113 | 0.7008 | 0.72507 | 0.6687 | 0.7008 | 0.67319 | 0.76794 | 0.7267 | 0.024272 |
| 1114 | 0.6013 | 0.64256 | 0.59909 | 0.6013 | 0.5509 | 0.6254 | 0.64861 | 0.041259 |
| 1115 | 0.60377 | 0.6199 | 0.5978 | 0.60377 | 0.57186 | 0.61239 | 0.62229 | 0.01613 |

**Timing and targets**

* For B at 300 and A at 300 updates, the geometric mean CPU ratio was 1.641× [1.523, 1.770].
* For B at 163 and A at 300 updates, the geometric mean CPU ratio was 0.894× [0.833, 0.965].
* At the last registered target, mean skill over persistence was 0.5921 for B and 0.5969 for D. B improved this skill on 0 of 5 seeds. Both skill and the primary outcome improved on 0 of 5 seeds.
* B has 1,546 trainable parameters. Each fit used 4,800 presentations and 14,400 auxiliary targets.

## T3 · driven

Panel **scale** · λ 0.001 · **0/5** required intervals favor B · [Per-seed data](transfer/confirm/evaluation/per_seed.csv)

| Endpoint | Control | Budget | B | Control mean | Δ | Paired SD | Interval | Favors B |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| state NRMSE | A | 300 | 1.449 | 1.448 | 0.0010247 | 0.0037004 | [-0.0017638, 0.0040428] | No |
| state NRMSE | D | 300 | 1.449 | 1.448 | 0.0010247 | 0.0037004 | [-0.0017638, 0.0040428] | No |
| state NRMSE | C | 300 | 1.449 | 1.4503 | -0.0012776 | 0.0035265 | [-0.0044999, 0.0011302] | No |
| state NRMSE | E | 300 | 1.449 | 1.4476 | 0.0014002 | 0.0035596 | [-0.0012744, 0.0043115] | No |
| state NRMSE | A | prefix | 1.4436 | 1.448 | -0.0043391 | 0.044817 | [-0.037236, 0.03268] | No |
| absolute drift | A | 300 | 3.697 | 3.6912 | 0.0057746 | 0.018187 | [-0.0084935, 0.020023] | No |
| circular MSE | A | 300 | 2.2304 | 2.2289 | 0.0014893 | 0.0028554 | [-0.00058193, 0.0040465] | No |
| work balance MAE | A | 300 | 0.19684 | 0.19995 | -0.0031055 | 0.0078257 | [-0.0099373, 0.0029371] | No |

**State NRMSE by seed**

| Seed | A | B | C | D | E | Stop | Short | B − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1111 | 1.3675 | 1.3678 | 1.368 | 1.3675 | 1.368 | 1.3659 | 1.3676 | 0.00031892 |
| 1112 | 1.436 | 1.442 | 1.4408 | 1.436 | 1.4362 | 1.4426 | 1.4424 | 0.0060578 |
| 1113 | 1.5145 | 1.5123 | 1.5194 | 1.5145 | 1.5132 | 1.5153 | 1.5121 | -0.0021704 |
| 1114 | 1.4597 | 1.4632 | 1.4615 | 1.4597 | 1.4587 | 1.4616 | 1.4632 | 0.0034661 |
| 1115 | 1.4622 | 1.4596 | 1.4617 | 1.4622 | 1.4619 | 1.4599 | 1.4606 | -0.0025491 |

**Timing and targets**

* For B at 300 and A at 300 updates, the geometric mean CPU ratio was 1.599× [1.515, 1.678].
* For B at 181 and A at 300 updates, the geometric mean CPU ratio was 0.973× [0.926, 1.021].
* At the last registered target, mean skill over persistence was 0.6769 for B and 0.6751 for D. B improved this skill on 4 of 5 seeds. Both skill and the primary outcome improved on 1 of 5 seeds.
* B has 1,594 trainable parameters. Each fit used 4,800 presentations and 14,400 auxiliary targets.

## T4 · graph

Panel **scale** · λ 0.05 · **0/5** required intervals favor B · [Per-seed data](transfer/confirm/evaluation/per_seed.csv)

| Endpoint | Control | Budget | B | Control mean | Δ | Paired SD | Interval | Favors B |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| state NRMSE | A | 300 | 0.28725 | 0.28963 | -0.0023801 | 0.0085592 | [-0.0097812, 0.0034282] | No |
| state NRMSE | D | 300 | 0.28725 | 0.28963 | -0.0023801 | 0.0085592 | [-0.0097812, 0.0034282] | No |
| state NRMSE | C | 300 | 0.28725 | 0.28828 | -0.0010276 | 0.0067359 | [-0.0066575, 0.0038116] | No |
| state NRMSE | E | 300 | 0.28725 | 0.29165 | -0.0044031 | 0.0066875 | [-0.010322, 0.00010753] | No |
| state NRMSE | A | prefix | 0.28626 | 0.28963 | -0.0033726 | 0.019124 | [-0.019954, 0.010605] | No |
| angular momentum drift | A | 300 | 4.2171e-16 | 4.3191e-16 | -1.0201e-17 | 4.1e-17 | [-8.7516e-17, 6.9658e-17] | No |
| momentum drift | A | 300 | 7.0196e-16 | 7.0964e-16 | -7.68e-18 | 4.8029e-17 | [-9.0703e-17, 7.6478e-17] | No |
| true energy drift | A | 300 | 0.33962 | 0.34294 | -0.0033193 | 0.0095229 | [-0.012145, 0.0029613] | No |

**State NRMSE by seed**

| Seed | A | B | C | D | E | Stop | Short | B − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1111 | 0.27247 | 0.27564 | 0.27562 | 0.27247 | 0.27781 | 0.27681 | 0.27551 | 0.0031676 |
| 1112 | 0.28252 | 0.28518 | 0.27952 | 0.28252 | 0.28313 | 0.28427 | 0.28589 | 0.002664 |
| 1113 | 0.32279 | 0.30686 | 0.3177 | 0.32279 | 0.32197 | 0.31356 | 0.30813 | -0.015931 |
| 1114 | 0.26305 | 0.25721 | 0.26151 | 0.26305 | 0.26339 | 0.2656 | 0.25685 | -0.0058414 |
| 1115 | 0.30731 | 0.31135 | 0.30702 | 0.30731 | 0.31196 | 0.31563 | 0.31065 | 0.00404 |

**Timing and targets**

* For B at 300 and A at 300 updates, the geometric mean CPU ratio was 1.848× [1.669, 2.046].
* For B at 152 and A at 300 updates, the geometric mean CPU ratio was 0.929× [0.834, 1.047].
* At the last registered target, mean skill over persistence was -25 for B and -23.07 for D. B improved this skill on 3 of 5 seeds. Both skill and the primary outcome improved on 2 of 5 seeds.
* B has 1,733 trainable parameters. Each fit used 4,800 presentations and 43,200 auxiliary targets.

## X1 · strict

Panel **combo** · λ 0.001 · **0/5** required intervals favor B · [Per-seed data](trees/confirm/evaluation/per_seed.csv)

| Endpoint | Control | Budget | B | Control mean | Δ | Paired SD | Interval | Favors B |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| joint | A | 300 | 0 | 0 | 0 | 0 | [0, 0] | No |
| joint | D | 300 | 0 | 0 | 0 | 0 | [0, 0] | No |
| joint | C | 300 | 0 | 0 | 0 | 0 | [0, 0] | No |
| joint | E | 300 | 0 | 0 | 0 | 0 | [0, 0] | No |
| joint | A | prefix | 0 | 0 | 0 | 0 | [0, 0] | No |
| operands | A | 300 | 1 | 1 | 0 | 0 | [0, 0] | No |
| product | A | 300 | 0.9 | 0.9 | 0 | 0 | [0, 0] | No |
| shift | A | 300 | 0 | 0 | 0 | 0 | [0, 0] | No |
| verified | A | 300 | 0 | 0 | 0 | 0 | [0, 0] | No |

**Joint recognition by seed**

| Seed | A | B | C | D | E | Stop | Short | B − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1211 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1212 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1213 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1214 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1215 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Timing and targets**

* For B at 300 and A at 300 updates, the geometric mean CPU ratio was 2.590× [2.226, 2.881].
* For B at 129 and A at 300 updates, the geometric mean CPU ratio was 1.105× [0.953, 1.267].
* At the last registered target, mean skill over persistence was 0.1041 for B and 0.1125 for D. B improved this skill on 2 of 5 seeds. Both skill and the primary outcome improved on 0 of 5 seeds.
* B has 10,447 trainable parameters. Each fit used 4,800 presentations and 9,600 auxiliary targets.

## X2 · bridge

Panel **combo** · λ 0.001 · **0/5** required intervals favor B · [Per-seed data](trees/confirm/evaluation/per_seed.csv)

| Endpoint | Control | Budget | B | Control mean | Δ | Paired SD | Interval | Favors B |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| joint | A | 300 | 1 | 1 | 0 | 0 | [0, 0] | No |
| joint | D | 300 | 1 | 1 | 0 | 0 | [0, 0] | No |
| joint | C | 300 | 1 | 1 | 0 | 0 | [0, 0] | No |
| joint | E | 300 | 1 | 1 | 0 | 0 | [0, 0] | No |
| joint | A | prefix | 1 | 1 | 0 | 0 | [0, 0] | No |
| operands | A | 300 | 1 | 1 | 0 | 0 | [0, 0] | No |
| product | A | 300 | 1 | 1 | 0 | 0 | [0, 0] | No |
| shift | A | 300 | 1 | 1 | 0 | 0 | [0, 0] | No |
| verified | A | 300 | 1 | 1 | 0 | 0 | [0, 0] | No |

**Joint recognition by seed**

| Seed | A | B | C | D | E | Stop | Short | B − A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1211 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| 1212 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| 1213 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| 1214 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| 1215 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |

**Timing and targets**

* For B at 300 and A at 300 updates, the geometric mean CPU ratio was 2.787× [2.422, 3.127].
* For B at 109 and A at 300 updates, the geometric mean CPU ratio was 0.991× [0.855, 1.126].
* At the last registered target, mean skill over persistence was 0.4029 for B and 0.4003 for D. B improved this skill on 3 of 5 seeds. Both skill and the primary outcome improved on 0 of 5 seeds.
* B has 10,447 trainable parameters. Each fit used 4,800 presentations and 9,600 auxiliary targets.
