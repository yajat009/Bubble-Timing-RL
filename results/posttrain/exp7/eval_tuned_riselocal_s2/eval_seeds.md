# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+riselocal | 4 | 9.29 +- 1 | 1.78 +- 0.37 | 12.7 +- 13 | 1.11e+04 +- 8.9e+03 | 0.00274 +- 0.002 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| tuned+riselocal | 4 | 12.9 +- 1 | 0.889 +- 0.26 | 5.37 +- 1.3 | 8.33e+03 +- 3.6e+03 | 0.00212 +- 0.00019 |

