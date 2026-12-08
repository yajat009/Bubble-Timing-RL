# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+riselocal | 4 | 5.53 +- 0.45 | 5.89 +- 1.4 | 7.28 +- 2.6 | 3.19e+03 +- 8.7e+02 | 0.00343 +- 0.00059 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+riselocal | 4 | 6.54 +- 0.5 | 7.28 +- 1.1 | 53.4 +- 36 | 7.9e+03 +- 1.5e+03 | 0.00924 +- 0.00035 |

