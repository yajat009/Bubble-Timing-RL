# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 9.35 +- 1 | 1.8 +- 0.32 | 8.76 +- 1.5 | 6.35e+03 +- 6.6e+02 | 0.0027 +- 0.00092 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+shuffled | 4 | 17.2 +- 1.9 | 2.12 +- 0.61 | 6.65 +- 0.56 | 6.76e+03 +- 5.9e+02 | 0.00119 +- 0.0011 |

