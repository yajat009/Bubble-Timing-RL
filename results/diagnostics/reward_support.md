# How often do rollouts land near the simulation's departure rate?

**Experiment 1 gate: NOT PASSED. Every departure-rate and waiting-time number, and the win rule, is provisional.** Original rule, pass mark 0.85 (precision / recall). First label set (Yajat, a quick pass): simulation 0.72 / 0.53, rollout 0.50 / 0.77. Second label set (a person clicked through the clips, as reported by Yajat; not confirmed that they worked without seeing the first labels or results; the file was saved 10 minutes after the labeling kit was made): simulation 0.91 / 0.64, rollout 0.70 / 0.82. Both fail. A third set made by an AI (another Claude session) that had already seen the detector's answers and both label sets gives simulation 0.91 / 0.65, rollout 0.50 / 0.77; it is not blind and not a human check, and it does not count toward the gate. Limited to bubbles of 200 pixels or more with repeats merged (exploratory, chosen after the first score), the second set gives simulation 0.93 / 0.91 and rollout 0.82 / 0.93, so rollout precision still fails. The heat-flux, quiet-period and vapor-fraction columns, and the count of rising bubbles in crossings.md, do not use the detector.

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
