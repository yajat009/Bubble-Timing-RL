# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| rescaledtuned_s0 | 4 | 7.2 +- 1.1 | 2.65 +- 1.6 | 4.51 +- 1 | 4.29e+03 +- 1.3e+03 | 0.00604 +- 0.001 |
| rescaledtuned_s1 | 4 | 6.62 +- 0.4 | 3.17 +- 0.93 | 4.84 +- 1.9 | 6.77e+03 +- 6.4e+03 | 0.00363 +- 0.0022 |
| rescaledtuned_s2 | 4 | 8.71 +- 0.68 | 1.4 +- 0.23 | 4.92 +- 0.92 | 3.97e+03 +- 1.6e+03 | 0.00195 +- 0.0016 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| rescaledtuned_s0 | 4 | 11.4 +- 2 | 1.68 +- 0.48 | 3.74 +- 1.3 | 3.76e+03 +- 9.5e+02 | 0.0117 +- 0.0019 |
| rescaledtuned_s1 | 4 | 11.8 +- 0.61 | 0.78 +- 0.34 | 3.76 +- 1.8 | 4.56e+03 +- 2.2e+03 | 0.00835 +- 0.0037 |
| rescaledtuned_s2 | 4 | 14 +- 1.2 | 0.951 +- 0.39 | 2.67 +- 0.79 | 1.44e+03 +- 9.3e+02 | 0.00664 +- 0.0042 |

