# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+riselocal | 4 | 5.29 +- 0.66 | 7 +- 2.2 | 9.1 +- 4.3 | 1.72e+03 +- 1e+03 | 0.00135 +- 0.00033 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+riselocal | 4 | 8.64 +- 0.36 | 3.64 +- 0.54 | 12.8 +- 7 | 2.66e+03 +- 9.9e+02 | 0.00366 +- 0.0015 |

