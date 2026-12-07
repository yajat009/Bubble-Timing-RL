# Evaluation rollouts scored with three definitions of a departure

**Experiment 1 gate: NOT PASSED. Every departure-rate and waiting-time number, and the win rule, is provisional.** First labels (Yajat, Dec 7): simulation precision 0.72, recall 0.53; rollout precision 0.50, recall 0.77; pass mark 0.85. Yajat describes them as a quick first pass, and a second labeler will repeat the clips; both scores will be reported. Most missed simulation departures are bubbles under the detector's 200-pixel limit (19 of 30) or likely repeats within 10 frames (10 of 30), so the detector counts larger, separate departures, not every lift-off. The heat-flux, quiet-period and vapor-fraction columns do not use the detector.

Rate ratio: departures / simulation departures, same detector (1 = right). W1: waiting-time distance in frames (0 = right).

## Twall 97 (simulation per 100 frames: frozen 8.23, strict 7.07, loose 12.03)

| Method | Seeds | Rate ratio, frozen | strict | loose | W1, frozen | strict | loose |
|---|---|---|---|---|---|---|---|
| R2 | 3 | 0.88 +- 0.72 | 0.66 +- 0.40 | 1.15 +- 1.20 | 12.04 +- 8.31 | 14.12 +- 12.12 | 8.87 +- 5.08 |
| R3d | 3 | 0.73 +- 0.21 | 0.55 +- 0.14 | 0.81 +- 0.26 | 5.65 +- 5.60 | 12.33 +- 6.39 | 3.43 +- 3.24 |
| R4 | 3 | 0.45 +- 0.12 | 0.42 +- 0.10 | 0.47 +- 0.14 | 16.38 +- 6.74 | 21.42 +- 8.16 | 10.56 +- 4.98 |
| S | 1 | 0.36 +- nan | 0.36 +- nan | 0.30 +- nan | 20.60 +- nan | 24.37 +- nan | 18.50 +- nan |
| event | 3 | 0.45 +- 0.02 | 0.42 +- 0.03 | 0.45 +- 0.03 | 14.94 +- 1.35 | 19.35 +- 2.40 | 10.23 +- 1.48 |
| head | 3 | 0.36 +- 0.05 | 0.34 +- 0.03 | 0.36 +- 0.06 | 20.69 +- 2.90 | 26.89 +- 2.46 | 14.08 +- 2.35 |
| noise05 | 1 | 0.45 +- nan | 0.45 +- nan | 0.41 +- nan | 14.51 +- nan | 16.79 +- nan | 11.29 +- nan |
| noise1 | 1 | 0.41 +- nan | 0.36 +- nan | 0.45 +- nan | 16.91 +- nan | 24.50 +- nan | 9.52 +- nan |
| rescaled | 3 | 1.31 +- 0.14 | 0.65 +- 0.08 | 1.86 +- 0.24 | 2.74 +- 0.82 | 7.82 +- 2.70 | 3.66 +- 0.57 |
| rescaledtuned | 3 | 0.91 +- 0.13 | 0.53 +- 0.11 | 1.18 +- 0.22 | 2.41 +- 0.91 | 13.20 +- 4.73 | 1.80 +- 0.60 |

## Twall 107 (simulation per 100 frames: frozen 12.39, strict 8.12, loose 19.83)

| Method | Seeds | Rate ratio, frozen | strict | loose | W1, frozen | strict | loose |
|---|---|---|---|---|---|---|---|
| R2 | 3 | 0.73 +- 0.44 | 0.69 +- 0.25 | 0.87 +- 0.69 | 7.05 +- 5.50 | 7.72 +- 6.33 | 4.80 +- 2.79 |
| R3d | 2 | 0.66 +- 0.08 | 0.66 +- 0.05 | 0.67 +- 0.10 | 4.48 +- 1.46 | 6.34 +- 1.44 | 2.62 +- 1.07 |
| R4 | 3 | 0.55 +- 0.11 | 0.60 +- 0.10 | 0.53 +- 0.11 | 7.09 +- 2.74 | 8.72 +- 3.02 | 4.65 +- 1.74 |
| S | 1 | 0.37 +- nan | 0.51 +- nan | 0.32 +- nan | 13.19 +- nan | 11.78 +- nan | 10.59 +- nan |
| event | 3 | 0.60 +- 0.02 | 0.67 +- 0.03 | 0.58 +- 0.03 | 5.42 +- 0.27 | 6.20 +- 0.76 | 3.70 +- 0.41 |
| head | 3 | 0.53 +- 0.05 | 0.58 +- 0.03 | 0.51 +- 0.03 | 7.80 +- 1.26 | 9.26 +- 1.18 | 4.96 +- 0.65 |
| noise05 | 1 | 0.44 +- nan | 0.52 +- nan | 0.39 +- nan | 9.96 +- nan | 10.96 +- nan | 7.76 +- nan |
| noise1 | 1 | 0.54 +- nan | 0.59 +- nan | 0.57 +- nan | 7.22 +- nan | 8.66 +- nan | 4.08 +- nan |
| rescaled | 3 | 1.36 +- 0.22 | 0.79 +- 0.13 | 1.76 +- 0.24 | 1.89 +- 0.87 | 3.62 +- 2.38 | 2.05 +- 0.35 |
| rescaledtuned | 3 | 1.00 +- 0.11 | 0.66 +- 0.08 | 1.21 +- 0.14 | 1.14 +- 0.48 | 6.55 +- 2.04 | 0.90 +- 0.33 |
