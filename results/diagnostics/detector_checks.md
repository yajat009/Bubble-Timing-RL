# Detector checks that need no hand labels

**Status: Experiment 1 (hand labels) is pending.** These checks support the detector; they do not replace the labels.
Matches: within 3 frames and 10 px, one to one.

## 1. Drawn bubbles with known departure frames

Cells: precision / recall (departures found).

| Scenario | True departures | 512 grid | 128 grid | Second detector |
|---|---|---|---|---|
| clean | 40 | 1.00 / 1.00 (40) | 1.00 / 1.00 (40) | 1.00 / 1.00 (40) |
| stub left | 40 | 1.00 / 1.00 (40) | 1.00 / 1.00 (40) | 1.00 / 1.00 (40) |
| thin neck | 40 | 1.00 / 1.00 (40) | 1.00 / 1.00 (40) | 1.00 / 1.00 (40) |
| bounce | 40 | 1.00 / 1.00 (40) | 1.00 / 1.00 (40) | 0.62 / 0.62 (40) |
| passing bubble | 40 | 1.00 / 1.00 (40) | 1.00 / 1.00 (40) | 1.00 / 1.00 (40) |
| merged pair | 40 | 0.75 / 0.75 (40) | 0.90 / 0.90 (40) | 0.62 / 0.62 (40) |
| collapse at wall | 0 | - / - (0) | - / - (0) | - / - (0) |

## 2 and 3. Agreement with the frozen 512 x 512 detector on real files

Precision: share of the frozen detector's events that the other detector also finds. Recall: share of the other detector's events that the frozen detector finds.

| Source | Frozen | Second detector | Precision | Recall | 128 grid | Precision | Recall |
|---|---|---|---|---|---|---|---|
| 97 simulation | 162 | 137 | 0.75 | 0.89 | 156 | 0.96 | 0.99 |
| 107 simulation | 228 | 157 | 0.58 | 0.85 | 235 | 0.96 | 0.93 |
| 97 S | 28 | 28 | 0.79 | 0.79 | 29 | 0.96 | 0.93 |
| 97 L | 42 | 38 | 0.76 | 0.84 | 41 | 0.95 | 0.98 |
| 97 head | 47 | 39 | 0.70 | 0.85 | 46 | 0.91 | 0.93 |
| 97 R2s0 | 69 | 58 | 0.70 | 0.83 | 74 | 0.97 | 0.91 |
| 97 R3s0 | 68 | 59 | 0.71 | 0.81 | 73 | 0.90 | 0.84 |
| 107 S | 137 | 112 | 0.68 | 0.83 | 141 | 0.91 | 0.88 |
| 107 L | 27 | 22 | 0.81 | 1.00 | 29 | 1.00 | 0.93 |
| 107 head | 115 | 82 | 0.57 | 0.79 | 127 | 0.90 | 0.82 |
| 107 R2s0 | 102 | 84 | 0.62 | 0.75 | 109 | 0.94 | 0.88 |
| 107 R3s0 | 173 | 110 | 0.50 | 0.78 | 186 | 0.87 | 0.81 |
| **all simulations** | 390 | 294 | 0.65 | 0.87 | 391 | 0.96 | 0.96 |
| **all rollouts** | 808 | 632 | 0.63 | 0.81 | 855 | 0.92 | 0.87 |

## 4. One threshold changed at a time

Simulation columns: departures per 100 frames. Rollout columns: rate divided by the simulation's rate with the same thresholds.

| Setting | 97 simulation | 107 simulation | 97 S | 97 L | 97 head | 97 R2s0 | 97 R3s0 | 107 S | 107 L | 107 head | 107 R2s0 | 107 R3s0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen | 8.54 | 12.03 | 0.17 | 0.26 | 0.29 | 0.43 | 0.42 | 0.60 | 0.12 | 0.50 | 0.45 | 0.76 |
| WALL_ROWS 1 | 8.49 | 12.39 | 0.18 | 0.27 | 0.31 | 0.47 | 0.49 | 0.64 | 0.11 | 0.57 | 0.48 | 0.82 |
| WALL_ROWS 4 | 7.96 | 11.13 | 0.18 | 0.26 | 0.29 | 0.44 | 0.42 | 0.60 | 0.13 | 0.47 | 0.44 | 0.68 |
| GROW 3 | 8.54 | 12.03 | 0.17 | 0.26 | 0.29 | 0.43 | 0.42 | 0.60 | 0.12 | 0.50 | 0.45 | 0.76 |
| GROW 9 | 8.54 | 12.03 | 0.17 | 0.26 | 0.29 | 0.43 | 0.42 | 0.60 | 0.12 | 0.50 | 0.45 | 0.76 |
| MIN_AREA 100 | 9.49 | 13.45 | 0.16 | 0.24 | 0.27 | 0.41 | 0.39 | 0.55 | 0.11 | 0.48 | 0.42 | 0.76 |
| MIN_AREA 400 | 6.75 | 10.60 | 0.19 | 0.27 | 0.34 | 0.50 | 0.48 | 0.66 | 0.12 | 0.51 | 0.45 | 0.79 |
| KEEP_FRAC 0.15 | 8.54 | 12.03 | 0.17 | 0.26 | 0.29 | 0.43 | 0.42 | 0.60 | 0.12 | 0.50 | 0.45 | 0.76 |
| KEEP_FRAC 0.5 | 8.54 | 12.03 | 0.17 | 0.26 | 0.28 | 0.42 | 0.41 | 0.60 | 0.12 | 0.50 | 0.44 | 0.76 |
| DEBOUNCE 0.5 | 8.97 | 13.71 | 0.18 | 0.26 | 0.28 | 0.42 | 0.43 | 0.57 | 0.10 | 0.47 | 0.42 | 0.71 |
| DEBOUNCE 2 | 7.17 | 10.65 | 0.20 | 0.28 | 0.34 | 0.48 | 0.49 | 0.60 | 0.13 | 0.52 | 0.48 | 0.74 |
| second | 7.23 | 8.28 | 0.20 | 0.28 | 0.28 | 0.42 | 0.43 | 0.71 | 0.14 | 0.52 | 0.54 | 0.70 |
| coarse | 8.23 | 12.39 | 0.19 | 0.26 | 0.30 | 0.47 | 0.47 | 0.60 | 0.12 | 0.54 | 0.46 | 0.79 |
