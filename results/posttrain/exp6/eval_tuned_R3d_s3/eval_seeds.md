# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+R3d | 4 | 6.06 +- 0.3 | 4.35 +- 0.7 | 6.16 +- 2.7 | 7.34e+03 +- 4.5e+03 | 0.00675 +- 0.0011 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+R3d | 4 | 10.1 +- 1 | 2.21 +- 1 | 3.79 +- 0.44 | 2.17e+03 +- 2.4e+02 | 0.0113 +- 0.00052 |

