# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+riselocal | 4 | 11.2 +- 0.7 | 3.06 +- 0.57 | 4.6 +- 0.88 | 3.35e+03 +- 1.8e+03 | 0.00671 +- 0.0011 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+riselocal | 4 | 15 +- 0.56 | 1.26 +- 0.28 | 5.4 +- 3 | 2.85e+03 +- 4.4e+02 | 0.0128 +- 0.00055 |

