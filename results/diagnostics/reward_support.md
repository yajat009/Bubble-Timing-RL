# How often do rollouts land near the simulation's departure rate?

**Experiment 1 gate: NOT PASSED. Every departure-rate and waiting-time number, and the win rule, is provisional.** First labels (Yajat, Dec 7): simulation precision 0.72, recall 0.53; rollout precision 0.50, recall 0.77; pass mark 0.85. Yajat describes them as a quick first pass, and a second labeler will repeat the clips; both scores will be reported. Most missed simulation departures are bubbles under the detector's 200-pixel limit (19 of 30) or likely repeats within 10 frames (10 of 30), so the detector counts larger, separate departures, not every lift-off. The heat-flux, quiet-period and vapor-fraction columns do not use the detector.

Rates are divided by the simulation's rate (1 = right).

| Twall | Method | Rollouts | Mean | Std | Lowest | Highest | Within 20% | z of the simulation |
|---|---|---|---|---|---|---|---|---|
| 97 | R2 | 12 | 0.88 | 0.62 | 0.25 | 1.96 | 0 of 12 | 0.2 |
| 97 | R3d | 12 | 0.71 | 0.20 | 0.44 | 1.05 | 5 of 12 | 1.5 |
| 97 | R4 | 12 | 0.45 | 0.13 | 0.28 | 0.67 | 0 of 12 | 4.1 |
| 97 | event | 12 | 0.45 | 0.07 | 0.38 | 0.58 | 0 of 12 | 8.4 |
| 97 | head | 12 | 0.37 | 0.07 | 0.27 | 0.51 | 0 of 12 | 9.4 |
| 97 | noise05 | 4 | 0.31 | 0.05 | 0.24 | 0.35 | 0 of 4 | 14.1 |
| 97 | noise1 | 4 | 0.39 | 0.12 | 0.25 | 0.49 | 0 of 4 | 5.0 |
| 97 | rescaled | 12 | 1.44 | 0.19 | 1.21 | 1.75 | 0 of 12 | -2.4 |
| 97 | rescaledtuned | 12 | 0.91 | 0.15 | 0.72 | 1.16 | 9 of 12 | 0.6 |
| 107 | R2 | 12 | 0.73 | 0.38 | 0.24 | 1.37 | 2 of 12 | 0.7 |
| 107 | R3d | 12 | 0.64 | 0.12 | 0.40 | 0.80 | 1 of 12 | 3.0 |
| 107 | R4 | 12 | 0.55 | 0.10 | 0.44 | 0.72 | 0 of 12 | 4.6 |
| 107 | event | 12 | 0.60 | 0.05 | 0.50 | 0.71 | 0 of 12 | 7.5 |
| 107 | head | 12 | 0.50 | 0.11 | 0.34 | 0.67 | 0 of 12 | 4.6 |
| 107 | noise05 | 4 | 0.52 | 0.05 | 0.46 | 0.59 | 0 of 4 | 9.0 |
| 107 | noise1 | 4 | 0.57 | 0.06 | 0.54 | 0.66 | 0 of 4 | 7.5 |
| 107 | rescaled | 12 | 1.42 | 0.19 | 1.14 | 1.69 | 2 of 12 | -2.2 |
| 107 | rescaledtuned | 12 | 1.00 | 0.15 | 0.78 | 1.28 | 10 of 12 | -0.0 |
