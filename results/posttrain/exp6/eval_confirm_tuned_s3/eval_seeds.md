# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| rescaledtuned_s3 | 4 | 7.43 +- 0.47 | 1.93 +- 0.47 | 5.51 +- 1.8 | 7.11e+03 +- 5.9e+03 | 0.00352 +- 0.0028 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| rescaledtuned_s3 | 4 | 16.3 +- 1.8 | 1.74 +- 0.64 | 3.77 +- 1.3 | 4.21e+03 +- 2.1e+03 | 0.00232 +- 0.0012 |

