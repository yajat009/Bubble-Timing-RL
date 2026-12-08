# Evaluation rollouts scored with three definitions of a departure

**Experiment 1 gate: NOT PASSED. Every departure-rate and waiting-time number, and the win rule, is provisional.** Original rule, pass mark 0.85 (precision / recall). First label set (Yajat, a quick pass): simulation 0.72 / 0.53, rollout 0.50 / 0.77. Second label set (a person clicked through the clips, as reported by Yajat; not confirmed that they worked without seeing the first labels or results; the file was saved 10 minutes after the labeling kit was made): simulation 0.91 / 0.64, rollout 0.70 / 0.82. Both fail. A third set made by an AI (another Claude session) that had already seen the detector's answers and both label sets gives simulation 0.91 / 0.65, rollout 0.50 / 0.77; it is not blind and not a human check, and it does not count toward the gate. Limited to bubbles of 200 pixels or more with repeats merged (exploratory, chosen after the first score), the second set gives simulation 0.93 / 0.91 and rollout 0.82 / 0.93, so rollout precision still fails. The heat-flux, quiet-period and vapor-fraction columns, and the count of rising bubbles in crossings.md, do not use the detector.

Rate ratio: departures / simulation departures, same detector (1 = right). W1: waiting-time distance in frames (0 = right).

## Twall 85 (simulation per 100 frames: frozen 0.84, strict 0.79, loose 0.84)

| Method | Seeds | Rate ratio, frozen | strict | loose | W1, frozen | strict | loose |
|---|---|---|---|---|---|---|---|
| R2 | 3 | 4.78 +- 2.69 | 3.46 +- 1.05 | 10.36 +- 9.82 | 53.79 +- 14.65 | 51.12 +- 12.52 | 63.50 +- 14.47 |
| R3d | 3 | 3.86 +- 1.23 | 2.96 +- 0.83 | 5.70 +- 1.85 | 49.48 +- 11.91 | 44.17 +- 14.40 | 59.95 +- 8.90 |
| R4 | 3 | 3.72 +- 1.25 | 3.01 +- 1.01 | 5.37 +- 2.16 | 50.17 +- 8.72 | 46.92 +- 11.09 | 59.81 +- 7.52 |
| S | 1 | 1.38 +- nan | 1.33 +- nan | 1.50 +- nan | 13.51 +- nan | 17.50 +- nan | 17.52 +- nan |
| ensL | 1 | 1.23 +- nan | 1.13 +- nan | 1.60 +- nan | 18.37 +- nan | 24.78 +- nan | 28.26 +- nan |
| ensS | 1 | 1.45 +- nan | 1.43 +- nan | 1.71 +- nan | 25.42 +- nan | 25.32 +- nan | 32.10 +- nan |
| event | 3 | 2.41 +- 0.47 | 2.06 +- 0.34 | 3.21 +- 0.58 | 33.41 +- 9.39 | 27.75 +- 9.33 | 45.75 +- 6.05 |
| head | 3 | 2.22 +- 0.34 | 2.08 +- 0.31 | 2.88 +- 0.49 | 31.62 +- 7.59 | 31.71 +- 8.26 | 43.15 +- 7.10 |
| rescaledtuned | 3 | 5.64 +- 1.49 | 3.35 +- 0.80 | 10.03 +- 3.00 | 61.35 +- 4.73 | 51.31 +- 7.87 | 70.69 +- 2.98 |

## Twall 97 (simulation per 100 frames: frozen 8.23, strict 7.07, loose 12.03)

| Method | Seeds | Rate ratio, frozen | strict | loose | W1, frozen | strict | loose |
|---|---|---|---|---|---|---|---|
| R2 | 3 | 0.88 +- 0.72 | 0.66 +- 0.40 | 1.15 +- 1.20 | 12.04 +- 8.31 | 14.12 +- 12.12 | 8.87 +- 5.08 |
| R3d | 3 | 0.71 +- 0.19 | 0.53 +- 0.13 | 0.78 +- 0.22 | 6.15 +- 5.21 | 13.33 +- 6.25 | 3.67 +- 3.06 |
| R4 | 3 | 0.45 +- 0.12 | 0.42 +- 0.10 | 0.47 +- 0.14 | 16.38 +- 6.74 | 21.42 +- 8.16 | 10.56 +- 4.98 |
| S | 1 | 0.36 +- nan | 0.36 +- nan | 0.30 +- nan | 20.60 +- nan | 24.37 +- nan | 18.50 +- nan |
| SchaosA30 | 1 | 0.26 +- nan | 0.28 +- nan | 0.22 +- nan | 35.37 +- nan | 39.12 +- nan | 30.18 +- nan |
| SchaosV100 | 1 | 0.27 +- nan | 0.28 +- nan | 0.24 +- nan | 33.11 +- nan | 36.42 +- nan | 25.98 +- nan |
| ensL | 1 | 0.23 +- nan | 0.24 +- nan | 0.25 +- nan | 34.68 +- nan | 39.68 +- nan | 23.60 +- nan |
| ensS | 1 | 0.27 +- nan | 0.28 +- nan | 0.24 +- nan | 33.11 +- nan | 36.42 +- nan | 25.98 +- nan |
| event | 3 | 0.45 +- 0.02 | 0.42 +- 0.03 | 0.45 +- 0.03 | 14.94 +- 1.35 | 19.35 +- 2.40 | 10.23 +- 1.48 |
| head | 3 | 0.36 +- 0.05 | 0.34 +- 0.03 | 0.36 +- 0.06 | 20.69 +- 2.90 | 26.89 +- 2.46 | 14.08 +- 2.35 |
| noise05 | 1 | 0.45 +- nan | 0.45 +- nan | 0.41 +- nan | 14.51 +- nan | 16.79 +- nan | 11.29 +- nan |
| noise1 | 1 | 0.41 +- nan | 0.36 +- nan | 0.45 +- nan | 16.91 +- nan | 24.50 +- nan | 9.52 +- nan |
| rescaled | 3 | 1.31 +- 0.14 | 0.65 +- 0.08 | 1.86 +- 0.24 | 2.74 +- 0.82 | 7.82 +- 2.70 | 3.66 +- 0.57 |
| rescaledtuned | 6 | 0.91 +- 0.09 | 0.54 +- 0.07 | 1.18 +- 0.15 | 2.14 +- 0.67 | 12.36 +- 3.20 | 1.74 +- 0.41 |
| tuned+R3d | 6 | 1.13 +- 0.35 | 0.58 +- 0.13 | 1.50 +- 0.52 | 3.39 +- 0.93 | 10.98 +- 5.08 | 2.89 +- 1.16 |
| tuned+R4 | 3 | 0.93 +- 0.24 | 0.52 +- 0.07 | 1.31 +- 0.51 | 3.48 +- 0.49 | 13.69 +- 3.67 | 2.38 +- 1.20 |
| tuned+rise | 6 | 1.11 +- 0.14 | 0.58 +- 0.08 | 1.47 +- 0.24 | 2.71 +- 1.93 | 10.27 +- 3.25 | 2.99 +- 1.29 |
| tuned+riselocal | 6 | 1.19 +- 0.46 | 0.63 +- 0.17 | 1.58 +- 0.62 | 4.52 +- 1.89 | 10.18 +- 7.55 | 3.18 +- 1.16 |
| tuned+shuffled | 6 | 1.22 +- 0.34 | 0.68 +- 0.12 | 1.65 +- 0.54 | 2.44 +- 1.56 | 7.11 +- 3.50 | 2.93 +- 1.23 |

## Twall 107 (simulation per 100 frames: frozen 12.39, strict 8.12, loose 19.83)

| Method | Seeds | Rate ratio, frozen | strict | loose | W1, frozen | strict | loose |
|---|---|---|---|---|---|---|---|
| R2 | 3 | 0.73 +- 0.44 | 0.69 +- 0.25 | 0.87 +- 0.69 | 7.05 +- 5.50 | 7.72 +- 6.33 | 4.80 +- 2.79 |
| R3d | 3 | 0.64 +- 0.07 | 0.62 +- 0.08 | 0.67 +- 0.07 | 4.95 +- 1.31 | 7.85 +- 2.82 | 2.69 +- 0.77 |
| R4 | 3 | 0.55 +- 0.11 | 0.60 +- 0.10 | 0.53 +- 0.11 | 7.09 +- 2.74 | 8.72 +- 3.02 | 4.65 +- 1.74 |
| S | 1 | 0.37 +- nan | 0.51 +- nan | 0.32 +- nan | 13.19 +- nan | 11.78 +- nan | 10.59 +- nan |
| SchaosA30 | 1 | 0.48 +- nan | 0.59 +- nan | 0.40 +- nan | 8.77 +- nan | 8.47 +- nan | 7.66 +- nan |
| SchaosV100 | 1 | 0.41 +- nan | 0.52 +- nan | 0.35 +- nan | 12.37 +- nan | 12.35 +- nan | 10.12 +- nan |
| ensL | 1 | 0.11 +- nan | 0.14 +- nan | 0.10 +- nan | 56.30 +- nan | 63.11 +- nan | 40.72 +- nan |
| ensS | 1 | 0.41 +- nan | 0.52 +- nan | 0.35 +- nan | 12.37 +- nan | 12.35 +- nan | 10.12 +- nan |
| event | 3 | 0.60 +- 0.02 | 0.67 +- 0.03 | 0.58 +- 0.03 | 5.42 +- 0.27 | 6.20 +- 0.76 | 3.70 +- 0.41 |
| head | 3 | 0.53 +- 0.05 | 0.58 +- 0.03 | 0.51 +- 0.03 | 7.80 +- 1.26 | 9.26 +- 1.18 | 4.96 +- 0.65 |
| noise05 | 1 | 0.44 +- nan | 0.52 +- nan | 0.39 +- nan | 9.96 +- nan | 10.96 +- nan | 7.76 +- nan |
| noise1 | 1 | 0.54 +- nan | 0.59 +- nan | 0.57 +- nan | 7.22 +- nan | 8.66 +- nan | 4.08 +- nan |
| rescaled | 3 | 1.36 +- 0.22 | 0.79 +- 0.13 | 1.76 +- 0.24 | 1.89 +- 0.87 | 3.62 +- 2.38 | 2.05 +- 0.35 |
| rescaledtuned | 6 | 1.07 +- 0.14 | 0.72 +- 0.10 | 1.28 +- 0.17 | 1.08 +- 0.51 | 5.09 +- 2.29 | 1.05 +- 0.39 |
| tuned+R3d | 6 | 1.12 +- 0.25 | 0.73 +- 0.12 | 1.36 +- 0.36 | 1.76 +- 0.47 | 4.92 +- 2.22 | 1.29 +- 0.65 |
| tuned+R4 | 3 | 0.94 +- 0.17 | 0.66 +- 0.10 | 1.22 +- 0.33 | 1.54 +- 0.76 | 6.54 +- 3.14 | 1.07 +- 0.65 |
| tuned+rise | 6 | 1.00 +- 0.28 | 0.66 +- 0.16 | 1.23 +- 0.41 | 2.53 +- 2.38 | 7.33 +- 5.48 | 1.97 +- 0.85 |
| tuned+riselocal | 6 | 1.08 +- 0.41 | 0.69 +- 0.21 | 1.29 +- 0.52 | 3.02 +- 2.31 | 7.41 +- 7.32 | 1.89 +- 0.94 |
| tuned+shuffled | 6 | 1.18 +- 0.31 | 0.75 +- 0.13 | 1.45 +- 0.43 | 1.85 +- 0.99 | 4.44 +- 2.55 | 1.58 +- 0.60 |

## Twall 117 (simulation per 100 frames: frozen 13.92, strict 9.12, loose 21.57)

| Method | Seeds | Rate ratio, frozen | strict | loose | W1, frozen | strict | loose |
|---|---|---|---|---|---|---|---|
| R2 | 3 | 0.62 +- 0.12 | 0.61 +- 0.06 | 0.72 +- 0.23 | 6.20 +- 2.05 | 8.68 +- 2.44 | 3.63 +- 1.39 |
| R3d | 3 | 0.74 +- 0.01 | 0.65 +- 0.02 | 0.83 +- 0.06 | 2.37 +- 0.39 | 5.90 +- 0.33 | 1.15 +- 0.20 |
| R4 | 3 | 0.66 +- 0.06 | 0.64 +- 0.04 | 0.68 +- 0.01 | 3.90 +- 1.04 | 6.45 +- 0.78 | 2.26 +- 0.07 |
| S | 1 | 0.51 +- nan | 0.60 +- nan | 0.44 +- nan | 6.93 +- nan | 7.04 +- nan | 5.96 +- nan |
| ensL | 1 | 0.17 +- nan | 0.22 +- nan | 0.16 +- nan | 33.41 +- nan | 36.65 +- nan | 22.83 +- nan |
| ensS | 1 | 0.47 +- nan | 0.56 +- nan | 0.41 +- nan | 8.09 +- nan | 8.55 +- nan | 6.48 +- nan |
| event | 3 | 0.74 +- 0.03 | 0.76 +- 0.01 | 0.77 +- 0.06 | 2.68 +- 0.32 | 3.63 +- 0.22 | 1.50 +- 0.38 |
| head | 3 | 0.72 +- 0.09 | 0.72 +- 0.07 | 0.76 +- 0.11 | 2.89 +- 1.13 | 4.51 +- 1.36 | 1.63 +- 0.67 |
| rescaledtuned | 3 | 1.13 +- 0.07 | 0.72 +- 0.09 | 1.47 +- 0.12 | 0.94 +- 0.35 | 4.45 +- 1.56 | 1.43 +- 0.27 |
