# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 7.31 +- 0.69 | 2.25 +- 1.2 | 37.1 +- 29 | 4.52e+03 +- 1.4e+03 | 0.00506 +- 0.00084 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 9.14 +- 0.59 | 3.05 +- 0.66 | 66 +- 28 | 8.44e+03 +- 1.2e+03 | 0.00917 +- 0.00046 |

