# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 15.3 +- 0.66 | 5.51 +- 0.26 | 9.22 +- 0.23 | 5.18e+03 +- 1.7e+03 | 0.00206 +- 0.0011 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 20 +- 0.8 | 2.92 +- 0.2 | 5.31 +- 0.6 | 6.56e+03 +- 3.5e+03 | 0.00134 +- 0.0012 |

