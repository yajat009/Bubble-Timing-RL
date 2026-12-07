# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 85 (simulation: 0.84 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| rescaledtuned_s0 | 2 | 4.33 +- 0.79 | 60 +- 4.1 | 29.2 +- 1.5 | 1.17e+04 +- 5.3e+03 | 0.0103 +- 0.0028 |
| rescaledtuned_s1 | 2 | 3.77 +- 0.45 | 57.4 +- 2.3 | 32.7 +- 6 | 8.56e+03 +- 2.6e+03 | 0.00729 +- 0.0012 |
| rescaledtuned_s2 | 2 | 6.17 +- 0.84 | 66.6 +- 2.2 | 966 +- 9.3e+02 | 1.08e+04 +- 1.2e+02 | 0.0123 +- 0.0013 |

## Twall 117 (simulation: 13.92 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| rescaledtuned_s0 | 2 | 14.7 +- 0.34 | 0.555 +- 0.095 | 1.74 +- 0.67 | 2.59e+03 +- 32 | 0.0217 +- 0.0017 |
| rescaledtuned_s1 | 2 | 16 +- 0.63 | 1.03 +- 0.14 | 3.14 +- 0.99 | 8e+03 +- 3.3e+03 | 0.016 +- 0.0059 |
| rescaledtuned_s2 | 2 | 16.6 +- 0.4 | 1.23 +- 0.094 | 2.37 +- 0.19 | 8.12e+03 +- 2.2e+03 | 0.00832 +- 0.00035 |

