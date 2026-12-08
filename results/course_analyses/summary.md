# Course analyses: summary (Dec 7, 2026)

CPU only. No new rollouts and no new training. Inputs: 288 saved evaluation masks at Twall 97 and 107 (272 distinct), the 2 simulations, and the Exp 1 labels.
The Experiment 1 gate is **not passed**, so every number from the frozen detector is provisional. Rising counts, heat flux and vapor fraction do not use a detector.

| Method | Rising ratio, 97 | Rising ratio, 107 | Frozen ratio, 97 | Frozen ratio, 107 | Rank on rising, 97 / 107 | Rank on heat flux W1 | Rank on vapor fraction |
|---|---|---|---|---|---|---|---|
| S alone | 0.29 [0.26, 0.33] | 0.59 [0.54, 0.63] | 0.27 [0.24, 0.30] | 0.45 [0.40, 0.49] | 9 / 9 | 1 / 4 | 2 / 1 |
| Pretrained head | 0.36 [0.34, 0.40] | 0.63 [0.60, 0.67] | 0.36 [0.33, 0.43] | 0.53 [0.50, 0.58] | 8 / 8 | 8 / 2 | 4 / 4 |
| R2 | 0.62 [0.38, 0.97] | 0.71 [0.55, 0.98] | 0.88 [0.38, 1.70] | 0.73 [0.43, 1.23] | 1 / 2 | 5 / 6 | 9 / 9 |
| R3d | 0.54 [0.42, 0.68] | 0.65 [0.56, 0.74] | 0.71 [0.49, 0.83] | 0.64 [0.59, 0.71] | 3 / 7 | 9 / 9 | 8 / 7 |
| R4 | 0.43 [0.36, 0.54] | 0.65 [0.58, 0.77] | 0.45 [0.38, 0.59] | 0.55 [0.46, 0.67] | 7 / 6 | 2 / 3 | 3 / 2 |
| Departure-weighted head | 0.44 [0.41, 0.46] | 0.71 [0.68, 0.72] | 0.45 [0.43, 0.47] | 0.60 [0.58, 0.61] | 6 / 3 | 6 / 8 | 1 / 3 |
| Tuned noise | 0.55 [0.51, 0.60] | 0.76 [0.70, 0.84] | 0.91 [0.85, 0.97] | 1.07 [0.97, 1.18] | 4 / 4 | 3 / 1 | 5 / 8 |
| Tuned + R3d (Exp 6) | 0.60 [0.53, 0.68] | 0.79 [0.74, 0.84] | 1.13 [0.88, 1.38] | 1.12 [0.93, 1.30] | 1 / 1 | 4 / 5 | 7 / 5 |
| Tuned + R4 (Exp 6) | 0.53 [0.45, 0.60] | 0.70 [0.59, 0.77] | 0.93 [0.77, 1.20] | 0.94 [0.79, 1.12] | 5 / 5 | 7 / 7 | 6 / 6 |

Ratios: count / simulation count (1 = right), mean [95% bootstrap over training seeds]. Seeds 0-5 for tuned noise and tuned + R3d, 0-2 for the others. With 3 seeds
the interval is too narrow; `bootstrap.md` also gives t intervals. S is one checkpoint, so its interval is over its 16 rollouts. Ranks (1 = best of 9) use seeds 0-2.

| Other key numbers | 97 | 107 |
|---|---|---|
| Kendall tau, rising against strict / frozen | 0.99 / 0.37 | 0.89 / 0.44 |
| Kendall tau, rising against heat flux W1 / vapor fraction | -0.20 / -0.65 | -0.06 / -0.39 |
| Exp 6 gain in rising ratio, (tuned + R3d) - (tuned), seeds 0-5 | +0.049 [-0.033, +0.125] | +0.022 [-0.097, +0.107] |
| Mean wait between rising bubbles (frames): simulation / S / tuned noise | 15 / 55 / 28 | 14 / 25 / 19 |
| Median area at 1 length unit (cells): simulation / S / tuned noise | 44 / 85 / 63 | 62 / 84 / 64 |

| Label agreement (F1) | Simulation clips | Rollout clips |
|---|---|---|
| Set 1 against set 2 | 0.73 | 0.60 |
| Detector against set 1 / set 2 | 0.61 / 0.75 | 0.61 / 0.76 |

## Findings

1. **Measured: the Exp 6 gain is not confirmed.** The new seeds 3, 4, 5 give -0.188, +0.003 and +0.135 in rising ratio (mean of 97 and 107). The rule fixed before the runs needs all three to be positive. Over 6 seeds the gain is +0.036 [-0.068, +0.111].
2. **Measured: the best method depends on the count.** Tuned noise is 1st on frozen and 4th on rising at both temperatures. Its frozen ratio is 0.91 and 1.07, its rising ratio 0.55 and 0.76.
3. **Measured: snapshot metrics do not find the missing bubbles.** S alone is last on rising at both temperatures, but 1st and 4th on heat flux W1, and 2nd and 1st on vapor fraction. **Interpretation:** S makes fewer but larger bubbles that stay on the wall longer, which can hide the deficit.
4. **Measured: the timing error is mostly a rate error.** With each rollout's own rate, the KS distance to an exponential is 0.14 to 0.18 for every method; the simulation has 0.18 and 0.13. **Interpretation:** the shape of the waiting times is roughly right, but KS has low power here.
5. **Measured: the two label sets agree with each other (F1 0.73, 0.60) no better than the detector agrees with set 2 (0.75, 0.76).** **Interpretation:** the definition of a departure is itself unclear. The gate still fails, and it is not confirmed that set 2 was made without seeing set 1 or the results.

## Things to fix elsewhere (not changed here)

- The 8 `audit_S` rollouts at 97 and at 107 are bit-identical to `SchaosV100` (same seeds, same GPU type). They are not a second sample: S has 16 distinct rollouts per temperature, not 24.
- `rescored.md` gives 0.39 for the frozen ratio of `ensS` at 107; all 8 rollouts give 0.41, as in `audit_table.md`. `rescored.json` holds only 7 of the 8 (it was written before the last one was saved).
- `RESULTS_EXP5_EXP6.md` (point 4) still says that the confirmation is running.

## Checks

864 counts match `rescored.json` and `crossings.json`. Heat flux W1, vapor fraction and departure rate match `eval_seeds.json` for all 288 rollouts.

To repeat: `sbatch results/course_analyses/code/extract.sbatch` on HPC3 (writes `events.json`), then `python results/course_analyses/code/analyze.py` from the repo root.
