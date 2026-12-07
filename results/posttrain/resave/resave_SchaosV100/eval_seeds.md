# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| SchaosV100 | 8 | 2.24 +- 0.52 | 33.1 +- 9.1 | 25.5 +- 8.2 | 1.27e+03 +- 7.4e+02 | 0.00308 +- 0.0011 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| SchaosV100 | 8 | 5.1 +- 1.1 | 12.4 +- 5.1 | 7.57 +- 5.4 | 6.63e+03 +- 8.8e+03 | 0.00366 +- 0.0022 |

