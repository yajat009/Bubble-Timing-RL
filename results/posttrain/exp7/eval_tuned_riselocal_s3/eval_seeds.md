# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+riselocal | 4 | 14.3 +- 0.92 | 4.97 +- 0.44 | 4 +- 0.62 | 6.09e+03 +- 1.6e+03 | 0.0065 +- 0.00098 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+riselocal | 4 | 18.3 +- 0.37 | 2.45 +- 0.12 | 6.3 +- 4.2 | 1.27e+04 +- 4.6e+03 | 0.00748 +- 0.0019 |

