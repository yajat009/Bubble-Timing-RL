# Experiment 5: matched comparison

**Experiment 1 gate: NOT PASSED. Every departure-rate and waiting-time number, and the win rule, is provisional.** Original rule, pass mark 0.85 (precision / recall). First label set (Yajat, a quick pass): simulation 0.72 / 0.53, rollout 0.50 / 0.77. Second label set (a person clicked through the clips, as reported by Yajat; not confirmed that they worked without seeing the first labels or results; the file was saved 10 minutes after the labeling kit was made): simulation 0.91 / 0.64, rollout 0.70 / 0.82. Both fail. A third set made by an AI (another Claude session) that had already seen the detector's answers and both label sets gives simulation 0.91 / 0.65, rollout 0.50 / 0.77; it is not blind and not a human check, and it does not count toward the gate. Limited to bubbles of 200 pixels or more with repeats merged (exploratory, chosen after the first score), the second set gives simulation 0.93 / 0.91 and rollout 0.82 / 0.93, so rollout precision still fails. The heat-flux, quiet-period and vapor-fraction columns, and the count of rising bubbles in crossings.md, do not use the detector.

Mean +- std over training seeds (n = number of seeds; n = 1 shows the spread over evaluation rollouts).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Method | n | rate error | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|---|
| R2 | 3 | 4.84 +- 1.1 | 7.23 +- 5.9 | 12 +- 8.3 | 166 +- 2.7e+02 | 5.84e+03 +- 5.9e+03 | 0.0116 +- 0.01 |
| R3d | 3 | 2.4 +- 1.5 | 5.83 +- 1.5 | 6.15 +- 5.2 | 166 +- 2.7e+02 | 1.11e+04 +- 6.1e+03 | 0.00787 +- 0.0062 |
| R4 | 3 | 4.5 +- 0.98 | 3.72 +- 0.98 | 16.4 +- 6.7 | 4.68 +- 1.4 | 4.6e+03 +- 2.4e+03 | 0.00373 +- 0.0034 |
| S | 1 | 6.7 +- 0 | 1.53 +- 0 | 44 +- 0 | 39.1 +- 0 | 3.1e+03 +- 0 | 0.00322 +- 0 |
| head | 3 | 5.22 +- 0.39 | 3.01 +- 0.39 | 21.4 +- 4.3 | 164 +- 2.7e+02 | 7.85e+03 +- 2.2e+03 | 0.004 +- 0.0023 |
| noise1 | 1 | 5 +- 0.87 | 3.23 +- 0.87 | 19.1 +- 7.7 | 16.4 +- 15 | 1.91e+03 +- 1.1e+03 | 0.00145 +- 0.0012 |
| noise05 | 1 | 5.66 +- 0.35 | 2.57 +- 0.35 | 26 +- 6 | 16.5 +- 3.9 | 1.37e+03 +- 5.5e+02 | 0.00253 +- 0.0022 |
| event | 3 | 4.52 +- 0.17 | 3.71 +- 0.17 | 14.9 +- 1.4 | 6.03 +- 3.8 | 6.9e+03 +- 8.5e+02 | 0.00241 +- 0.00071 |
| rescaled | 3 | 3.61 +- 1.6 | 11.8 +- 1.6 | 3.5 +- 1 | 6.89 +- 1.3 | 5.2e+03 +- 3.2e+03 | 0.00575 +- 0.002 |
| rescaledtuned | 3 | 1.04 +- 0.56 | 7.51 +- 1.1 | 2.41 +- 0.91 | 4.76 +- 0.21 | 5.01e+03 +- 1.5e+03 | 0.00387 +- 0.0021 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Method | n | rate error | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|---|
| R2 | 3 | 5.25 +- 2.2 | 9.04 +- 5.4 | 7.05 +- 5.5 | 7.41 +- 3.2 | 6.37e+03 +- 4e+03 | 0.0107 +- 0.0063 |
| R3d | 3 | 4.51 +- 0.83 | 7.88 +- 0.83 | 4.95 +- 1.3 | 5.66 +- 2.2 | 1.71e+04 +- 1.3e+04 | 0.00871 +- 0.004 |
| R4 | 3 | 5.6 +- 1.4 | 6.79 +- 1.4 | 7.09 +- 2.7 | 6.09 +- 3.7 | 4.54e+03 +- 2.4e+03 | 0.0039 +- 0.0033 |
| S | 1 | 4.95 +- 0 | 7.44 +- 0 | 5.43 +- 0 | 4.37 +- 0 | 567 +- 0 | 0.00188 +- 0 |
| head | 3 | 6.19 +- 0.73 | 6.2 +- 0.73 | 8.65 +- 2.2 | 3.19 +- 0.62 | 5.13e+03 +- 2.5e+03 | 0.00535 +- 0.0026 |
| noise1 | 1 | 5.27 +- 0.61 | 7.12 +- 0.61 | 6.18 +- 1.1 | 4.42 +- 1.6 | 4.29e+03 +- 3.6e+03 | 0.00731 +- 0.00062 |
| noise05 | 1 | 5.96 +- 0.57 | 6.44 +- 0.57 | 7.64 +- 1.3 | 8.46 +- 4.6 | 1.64e+03 +- 8.3e+02 | 0.00334 +- 0.0021 |
| event | 3 | 4.92 +- 0.24 | 7.47 +- 0.24 | 5.42 +- 0.27 | 4.21 +- 1.9 | 8.08e+03 +- 4.1e+03 | 0.00423 +- 0.00069 |
| rescaled | 3 | 5.15 +- 2.3 | 17.5 +- 2.3 | 2.13 +- 0.77 | 3.35 +- 1.5 | 2.73e+03 +- 1.6e+03 | 0.0104 +- 0.0034 |
| rescaledtuned | 3 | 1.05 +- 0.54 | 12.4 +- 1.4 | 1.14 +- 0.48 | 3.39 +- 0.62 | 3.25e+03 +- 1.6e+03 | 0.00889 +- 0.0026 |

## Win rule

Baselines of the fixed rule: S, head, noise1, noise05, rescaled. Stricter rule, added Dec 7: also event, rescaledtuned.

- R2, fixed rule: no win (3 of 22 conditions met)
- R2, stricter rule: no win (3 of 30 conditions met)
- R3d, fixed rule: no win (8 of 22 conditions met)
- R3d, stricter rule: no win (8 of 30 conditions met)
- R4, fixed rule: no win (4 of 22 conditions met)
- R4, stricter rule: no win (4 of 30 conditions met)
