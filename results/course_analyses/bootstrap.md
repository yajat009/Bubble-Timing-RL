# 2. Uncertainty over training seeds

Experiment 1 gate: NOT passed. Frozen, strict and loose counts come from detectors that failed the hand-label check and are provisional. Rising counts, heat flux and vapor fraction do not use a departure detector.

## Method

- 10,000 bootstrap resamples of the training seeds with replacement. Each seed is the mean of its 4 rollouts. Rollouts are not resampled (changed from the first plan on request).
- The simulation count is held fixed. There is one simulation per temperature, so its own sampling error is not in these intervals.
- **With 3 seeds there are only 10 different resamples, and the interval can never be wider than the smallest and largest seed. It is too narrow.** The t interval (assumes normal seed means) is given next to it; use it when the two disagree.
- S alone is one checkpoint, so a seed interval does not exist. Its interval resamples its 16 rollouts and shows chaos of the rollout only. Do not compare its width with the others.
- S alone: 16 rollouts per temperature (8 on V100, 8 on A30). The 8 audit_S rollouts are bit-identical copies of the V100 ones (16 files), so they are counted once. S is one checkpoint: it has no training seeds.
- Other methods: 4 rollouts of 1,895 frames per training seed and temperature. One simulation per temperature.

## Twall 97: ratio to simulation (measured)

| Method | Count | Seeds | Mean | 95% bootstrap | 95% t |
|---|---|---|---|---|---|
| S alone | rising | 16 rollouts | 0.29 | [0.26, 0.33] | [0.26, 0.33] |
| S alone | frozen | 16 rollouts | 0.27 | [0.24, 0.30] | [0.23, 0.30] |
| Pretrained head | rising | 0, 1, 2 | 0.36 | [0.34, 0.40] | [0.26, 0.46] |
| Pretrained head | frozen | 0, 1, 2 | 0.36 | [0.33, 0.43] | [0.23, 0.50] |
| R2 | rising | 0, 1, 2 | 0.62 | [0.38, 0.97] | [-0.14, 1.39] |
| R2 | frozen | 0, 1, 2 | 0.88 | [0.38, 1.70] | [-0.90, 2.66] |
| R3d | rising | 0, 1, 2 | 0.54 | [0.42, 0.68] | [0.22, 0.87] |
| R3d | frozen | 0, 1, 2 | 0.71 | [0.49, 0.83] | [0.24, 1.17] |
| R4 | rising | 0, 1, 2 | 0.43 | [0.36, 0.54] | [0.19, 0.68] |
| R4 | frozen | 0, 1, 2 | 0.45 | [0.38, 0.59] | [0.16, 0.75] |
| Departure-weighted head | rising | 0, 1, 2 | 0.44 | [0.41, 0.46] | [0.38, 0.50] |
| Departure-weighted head | frozen | 0, 1, 2 | 0.45 | [0.43, 0.47] | [0.40, 0.50] |
| Tuned noise | rising | 0, 1, 2, 3, 4, 5 | 0.55 | [0.51, 0.60] | [0.48, 0.62] |
| Tuned noise | frozen | 0, 1, 2, 3, 4, 5 | 0.91 | [0.85, 0.97] | [0.81, 1.00] |
| Tuned + R3d (Exp 6) | rising | 0, 1, 2, 3, 4, 5 | 0.60 | [0.53, 0.68] | [0.49, 0.71] |
| Tuned + R3d (Exp 6) | frozen | 0, 1, 2, 3, 4, 5 | 1.13 | [0.88, 1.38] | [0.76, 1.49] |
| Tuned + R4 (Exp 6) | rising | 0, 1, 2 | 0.53 | [0.45, 0.60] | [0.34, 0.71] |
| Tuned + R4 (Exp 6) | frozen | 0, 1, 2 | 0.93 | [0.77, 1.20] | [0.34, 1.52] |

## Twall 107: ratio to simulation (measured)

| Method | Count | Seeds | Mean | 95% bootstrap | 95% t |
|---|---|---|---|---|---|
| S alone | rising | 16 rollouts | 0.59 | [0.54, 0.63] | [0.53, 0.64] |
| S alone | frozen | 16 rollouts | 0.45 | [0.40, 0.49] | [0.40, 0.49] |
| Pretrained head | rising | 0, 1, 2 | 0.63 | [0.60, 0.67] | [0.54, 0.72] |
| Pretrained head | frozen | 0, 1, 2 | 0.53 | [0.50, 0.58] | [0.41, 0.64] |
| R2 | rising | 0, 1, 2 | 0.71 | [0.55, 0.98] | [0.14, 1.29] |
| R2 | frozen | 0, 1, 2 | 0.73 | [0.43, 1.23] | [-0.35, 1.81] |
| R3d | rising | 0, 1, 2 | 0.65 | [0.56, 0.74] | [0.43, 0.87] |
| R3d | frozen | 0, 1, 2 | 0.64 | [0.59, 0.71] | [0.47, 0.80] |
| R4 | rising | 0, 1, 2 | 0.65 | [0.58, 0.77] | [0.39, 0.91] |
| R4 | frozen | 0, 1, 2 | 0.55 | [0.46, 0.67] | [0.27, 0.82] |
| Departure-weighted head | rising | 0, 1, 2 | 0.71 | [0.68, 0.72] | [0.64, 0.77] |
| Departure-weighted head | frozen | 0, 1, 2 | 0.60 | [0.58, 0.61] | [0.55, 0.65] |
| Tuned noise | rising | 0, 1, 2, 3, 4, 5 | 0.76 | [0.70, 0.84] | [0.66, 0.87] |
| Tuned noise | frozen | 0, 1, 2, 3, 4, 5 | 1.07 | [0.97, 1.18] | [0.92, 1.22] |
| Tuned + R3d (Exp 6) | rising | 0, 1, 2, 3, 4, 5 | 0.79 | [0.74, 0.84] | [0.71, 0.86] |
| Tuned + R3d (Exp 6) | frozen | 0, 1, 2, 3, 4, 5 | 1.12 | [0.93, 1.30] | [0.85, 1.38] |
| Tuned + R4 (Exp 6) | rising | 0, 1, 2 | 0.70 | [0.59, 0.77] | [0.46, 0.95] |
| Tuned + R4 (Exp 6) | frozen | 0, 1, 2 | 0.94 | [0.79, 1.12] | [0.52, 1.36] |

## Paired difference in rising ratio: (tuned + R3d) - (tuned noise), same seed (measured)

| Twall | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 |
|---|---|---|---|---|---|---|
| 97 | +0.124 | +0.114 | +0.020 | -0.118 | -0.026 | +0.180 |
| 107 | +0.111 | +0.148 | +0.009 | -0.258 | +0.031 | +0.091 |
| mean of 97 and 107 | +0.118 | +0.131 | +0.015 | -0.188 | +0.003 | +0.135 |

| Twall | Seeds | n | Mean | 95% bootstrap | 95% t |
|---|---|---|---|---|---|
| 97 | 0-2 (exploratory, found the claim): 0, 1, 2 | 3 | +0.086 | [+0.020, +0.124] | [-0.057, +0.229] |
| 97 | new seeds only: 3, 4, 5 | 3 | +0.012 | [-0.118, +0.180] | [-0.367, +0.391] |
| 97 | all complete: 0, 1, 2, 3, 4, 5 | 6 | +0.049 | [-0.033, +0.125] | [-0.067, +0.165] |
| 107 | 0-2 (exploratory, found the claim): 0, 1, 2 | 3 | +0.090 | [+0.009, +0.148] | [-0.089, +0.268] |
| 107 | new seeds only: 3, 4, 5 | 3 | -0.045 | [-0.258, +0.091] | [-0.508, +0.418] |
| 107 | all complete: 0, 1, 2, 3, 4, 5 | 6 | +0.022 | [-0.097, +0.107] | [-0.131, +0.176] |
| both | 0-2 (exploratory, found the claim): 0, 1, 2 | 3 | +0.088 | [+0.015, +0.131] | [-0.070, +0.246] |
| both | new seeds only: 3, 4, 5 | 3 | -0.017 | [-0.188, +0.135] | [-0.420, +0.387] |
| both | all complete: 0, 1, 2, 3, 4, 5 | 6 | +0.036 | [-0.068, +0.111] | [-0.095, +0.166] |

## What it shows

- **Measured: the Exp 6 claim is not confirmed.** The rule in `analysis/NEXT_RUNS.md` needs a positive difference for all 3 new seeds. They give -0.188, +0.003 and +0.135 (mean of 97 and 107); the mean is -0.017.
- **Measured:** over all 6 seeds the gain is +0.036, 95% bootstrap [-0.068, +0.111], so it is not different from 0. The first 3 seeds alone gave +0.088.
- **Interpretation:** there is no evidence that R3d adds rising bubbles on top of the tuned noise size. The interval is wide, so a gain or a loss of up to about 0.1 is still possible.
- **Measured:** the mean rising ratio is below 1 for all methods at both temperatures. All bootstrap intervals are below 1. The t intervals of R2 (3 seeds that differ a lot) include 1.
- **Measured:** for tuned noise, the frozen ratio is 0.91 [0.85, 0.97] at 97 and 1.07 [0.97, 1.18] at 107, but the rising ratio is only 0.55 [0.51, 0.60] and 0.76 [0.70, 0.84]. The gap between the two counts is much larger than the seed spread.
