# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 10.4 +- 1.3 | 2.32 +- 1.1 | 5.39 +- 1.8 | 4.47e+03 +- 1.2e+03 | 0.00132 +- 0.00083 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 14.4 +- 0.59 | 0.985 +- 0.27 | 5.28 +- 1.9 | 6.65e+03 +- 2.2e+03 | 0.00155 +- 0.0007 |

