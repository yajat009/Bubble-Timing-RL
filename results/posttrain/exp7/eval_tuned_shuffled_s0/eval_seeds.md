# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 9.37 +- 0.58 | 1.52 +- 0.54 | 6.28 +- 1.9 | 4.58e+03 +- 1.1e+03 | 0.00452 +- 0.0011 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 14.6 +- 1.7 | 1.22 +- 0.52 | 4.01 +- 1.2 | 7.75e+03 +- 4.2e+03 | 0.00596 +- 0.0022 |

