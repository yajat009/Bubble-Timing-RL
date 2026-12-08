# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 8.3 +- 0.62 | 1.22 +- 0.23 | 4.93 +- 1.7 | 2.32e+03 +- 8e+02 | 0.00119 +- 0.001 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 12.2 +- 0.94 | 0.815 +- 0.35 | 4.98 +- 2.4 | 3.68e+03 +- 3e+03 | 0.00166 +- 0.00089 |

