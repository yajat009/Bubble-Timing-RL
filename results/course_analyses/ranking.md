# 1. Does the ranking of methods depend on the metric?

Experiment 1 gate: NOT passed. Frozen, strict and loose counts come from detectors that failed the hand-label check and are provisional. Rising counts, heat flux and vapor fraction do not use a departure detector.

## Method

- Error of a count: |count ratio to simulation - 1|, per training seed (mean of its rollouts), then averaged over seeds (the `rate_error` rule of `summarize_exp5_v2.py`). Heat flux W1 and vapor fraction: distance per rollout, then the same averaging. Rank 1 = smallest error.
- Main table: training seeds 0-2 for every trained method (the same 3 pretrained heads).
- S alone: 16 rollouts per temperature (8 on V100, 8 on A30). The 8 audit_S rollouts are bit-identical copies of the V100 ones (16 files), so they are counted once. S is one checkpoint: it has no training seeds.
- Other methods: 4 rollouts of 1,895 frames per training seed and temperature. One simulation per temperature.
- Kendall tau: 1 = same order, 0 = unrelated, -1 = reversed. With 9 methods, |tau| must be at least 0.56 for p < 0.05, without correction for 15 pairs. The methods share backbones and heads, so they are not independent.
- Rank range: 2.5-97.5% of the rank when the 3 seeds are resampled (the same seeds for all methods). For S, its 16 rollouts are resampled.

## Twall 97: rank (error) [rank range]

| Method | frozen | strict | loose | rising | heat flux W1 | vapor fraction |
|---|---|---|---|---|---|---|
| S alone | 9 (0.732) [9-9] | 9 (0.722) [9-9] | 8 (0.767) [7-9] | 9 (0.705) [9-9] | 1 (3.22e+03) [1-4] | 2 (0.00299) [1-4] |
| Pretrained head | 8 (0.635) [7-8] | 8 (0.66) [7-8] | 7 (0.636) [5-7] | 8 (0.64) [7-8] | 8 (7.32e+03) [5-9] | 4 (0.00382) [2-8] |
| R2 | 7 (0.588) [4-8] | 1 (0.418) [1-8] | 9 (0.873) [3-9] | 1 (0.376) [1-8] | 5 (5.84e+03) [1-8] | 9 (0.0116) [5-9] |
| R3d | 3 (0.292) [2-5] | 3 (0.466) [2-6] | 2 (0.218) [1-4] | 3 (0.455) [1-6] | 9 (1.11e+04) [7-9] | 8 (0.00787) [1-8] |
| R4 | 5 (0.547) [5-7] | 7 (0.584) [5-7] | 5 (0.532) [2-6] | 7 (0.568) [4-7] | 2 (4.6e+03) [1-6] | 3 (0.00373) [1-7] |
| Departure-weighted head | 6 (0.549) [5-6] | 6 (0.578) [4-7] | 6 (0.551) [4-6] | 6 (0.562) [4-7] | 6 (6.9e+03) [4-7] | 1 (0.00241) [1-3] |
| Tuned noise | 1 (0.126) [1-1] | 4 (0.472) [2-5] | 1 (0.179) [1-4] | 4 (0.462) [2-5] | 3 (5.01e+03) [1-8] | 5 (0.00387) [2-7] |
| Tuned + R3d (Exp 6) | 4 (0.306) [3-4] | 2 (0.426) [1-3] | 4 (0.516) [1-9] | 1 (0.376) [1-2] | 4 (5.45e+03) [2-9] | 7 (0.00661) [3-9] |
| Tuned + R4 (Exp 6) | 2 (0.205) [2-3] | 5 (0.484) [2-5] | 3 (0.322) [1-9] | 5 (0.474) [3-5] | 7 (7.14e+03) [4-8] | 6 (0.00576) [4-8] |

Kendall tau, Twall 97 (measured)

|  | frozen | strict | loose | rising | heat flux W1 | vapor fraction |
|---|---|---|---|---|---|---|
| frozen | 1.00 | 0.33 | 0.83 | 0.37 | -0.11 | -0.22 |
| strict | 0.33 | 1.00 | 0.28 | 0.99 | -0.22 | -0.67 |
| loose | 0.83 | 0.28 | 1.00 | 0.31 | -0.17 | -0.17 |
| rising | 0.37 | 0.99 | 0.31 | 1.00 | -0.20 | -0.65 |
| heat flux W1 | -0.11 | -0.22 | -0.17 | -0.20 | 1.00 | 0.33 |
| vapor fraction | -0.22 | -0.67 | -0.17 | -0.65 | 0.33 | 1.00 |

Sensitivity, tau of rising against frozen / strict / loose / heat flux / vapor fraction:

- main (seeds 0-2, mean of seed errors): 0.37 / 0.99 / 0.31 / -0.20 / -0.65
- all complete seeds: 0.39 / 1.00 / 0.33 / -0.06 / -0.44
- error of the mean ratio, seeds 0-2: 0.56 / 1.00 / 0.72 / -0.22 / -0.67

## Twall 107: rank (error) [rank range]

| Method | frozen | strict | loose | rising | heat flux W1 | vapor fraction |
|---|---|---|---|---|---|---|
| S alone | 9 (0.553) [8-9] | 9 (0.445) [6-9] | 9 (0.626) [8-9] | 9 (0.413) [7-9] | 4 (5.43e+03) [1-8] | 1 (0.0035) [1-4] |
| Pretrained head | 8 (0.473) [7-8] | 8 (0.423) [5-9] | 7 (0.489) [6-8] | 8 (0.37) [5-8] | 2 (4.36e+03) [1-5] | 4 (0.0049) [1-6] |
| R2 | 6 (0.423) [4-9] | 1 (0.306) [1-9] | 8 (0.573) [6-9] | 2 (0.287) [1-9] | 6 (6.37e+03) [2-8] | 9 (0.0107) [5-9] |
| R3d | 4 (0.364) [4-6] | 6 (0.381) [3-8] | 4 (0.33) [1-4] | 7 (0.35) [4-9] | 9 (1.71e+04) [8-9] | 7 (0.00871) [5-8] |
| R4 | 7 (0.452) [5-8] | 7 (0.403) [4-9] | 6 (0.466) [2-7] | 6 (0.348) [2-9] | 3 (4.54e+03) [1-7] | 2 (0.0039) [1-7] |
| Departure-weighted head | 5 (0.397) [5-6] | 3 (0.333) [3-6] | 5 (0.42) [4-5] | 3 (0.295) [3-6] | 8 (8.08e+03) [4-9] | 3 (0.00423) [1-5] |
| Tuned noise | 1 (0.0846) [1-2] | 4 (0.339) [1-6] | 1 (0.21) [1-3] | 4 (0.295) [2-6] | 1 (3.25e+03) [1-3] | 8 (0.00889) [3-9] |
| Tuned + R3d (Exp 6) | 3 (0.207) [2-3] | 2 (0.308) [1-3] | 3 (0.306) [1-6] | 1 (0.206) [1-3] | 5 (5.65e+03) [3-7] | 5 (0.00604) [1-9] |
| Tuned + R4 (Exp 6) | 2 (0.142) [1-3] | 5 (0.341) [2-9] | 2 (0.222) [1-8] | 5 (0.297) [2-8] | 7 (7.2e+03) [3-8] | 6 (0.00609) [4-8] |

Kendall tau, Twall 107 (measured)

|  | frozen | strict | loose | rising | heat flux W1 | vapor fraction |
|---|---|---|---|---|---|---|
| frozen | 1.00 | 0.44 | 0.89 | 0.44 | -0.17 | -0.50 |
| strict | 0.44 | 1.00 | 0.33 | 0.89 | -0.17 | -0.50 |
| loose | 0.89 | 0.33 | 1.00 | 0.33 | -0.06 | -0.39 |
| rising | 0.44 | 0.89 | 0.33 | 1.00 | -0.06 | -0.39 |
| heat flux W1 | -0.17 | -0.17 | -0.06 | -0.06 | 1.00 | 0.11 |
| vapor fraction | -0.50 | -0.50 | -0.39 | -0.39 | 0.11 | 1.00 |

Sensitivity, tau of rising against frozen / strict / loose / heat flux / vapor fraction:

- main (seeds 0-2, mean of seed errors): 0.44 / 0.89 / 0.33 / -0.06 / -0.39
- all complete seeds: 0.56 / 0.94 / 0.33 / 0.06 / -0.33
- error of the mean ratio, seeds 0-2: 0.56 / 0.89 / 0.61 / -0.06 / -0.39

## What it shows

- **Measured:** the two counts that need a real rise (strict and rising) give almost the same order (tau 0.99 at 97, 0.89 at 107). So do frozen and loose (0.83, 0.89). Across the two groups the agreement is weak (0.28 to 0.44).
- **Measured:** tuned noise is 1st on frozen and loose at both temperatures, but 4th on strict and rising.
- **Measured:** S alone is last on rising, strict and frozen at both temperatures, but 1st (97) and 4th (107) on heat flux W1, and 2nd and 1st on vapor fraction.
- **Measured:** heat flux W1 has tau between -0.20 and -0.06 with the rising order. Vapor fraction has -0.65 (97) and -0.39 (107).
- **Interpretation:** a good snapshot score does not show that a method has the right number of bubbles. The negative sign for vapor fraction is not firm: with all complete seeds it is -0.44 and -0.33, under the 0.56 limit.
- **Limit:** ranks in the middle are not stable (see the rank ranges). R2 is 1st or 2nd on strict and rising, but its range is 1 to 8 or 9, because one seed is far higher than the other two. The agreement between frozen / loose and rising also rises (0.56 to 0.72) if the error is taken from the mean over seeds.
