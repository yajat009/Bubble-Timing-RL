# Evaluation spread over seeds (coarse 128 x 128 statistics)

Mean +- standard deviation over seeds of one 1,895-frame rollout each. departure_rate is per 100 frames; the other columns are distances to the simulation (0 = same).

## Twall 97 (simulation: 8.23 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| S | 1 | 1.53 +- 0 | 44 +- 0 | 39.1 +- 0 | 3.1e+03 +- 0 | 0.00322 +- 0 |
| head_s0 | 4 | 3.14 +- 0.37 | 19.7 +- 4.3 | 6.23 +- 1.7 | 5.58e+03 +- 3e+03 | 0.0066 +- 0.0024 |
| head_s1 | 4 | 2.57 +- 0.23 | 26.2 +- 3.2 | 6.81 +- 2 | 7.96e+03 +- 4.9e+03 | 0.00306 +- 0.002 |
| head_s2 | 4 | 3.31 +- 0.6 | 18.2 +- 5.1 | 478 +- 8.2e+02 | 1e+04 +- 8.8e+03 | 0.00236 +- 0.0015 |
| noise1 | 4 | 3.23 +- 0.87 | 19.1 +- 7.7 | 16.4 +- 15 | 1.91e+03 +- 1.1e+03 | 0.00145 +- 0.0012 |
| noise05 | 4 | 2.57 +- 0.35 | 26 +- 6 | 16.5 +- 3.9 | 1.37e+03 +- 5.5e+02 | 0.00253 +- 0.0022 |

## Twall 107 (simulation: 12.39 departures per 100 frames)

| Head | Seeds | departure_rate | waiting_times | quiet_periods | heat_flux_histogram | vapor_fraction |
|---|---|---|---|---|---|---|
| S | 1 | 7.44 +- 0 | 5.43 +- 0 | 4.37 +- 0 | 567 +- 0 | 0.00188 +- 0 |
| head_s0 | 4 | 6.06 +- 1 | 8.73 +- 2.6 | 3.22 +- 0.43 | 2.7e+03 +- 1.1e+03 | 0.00723 +- 0.0043 |
| head_s1 | 4 | 5.55 +- 1.4 | 10.8 +- 3.9 | 3.79 +- 1.3 | 4.98e+03 +- 6.3e+02 | 0.00647 +- 0.0053 |
| head_s2 | 4 | 6.99 +- 1 | 6.47 +- 2 | 2.56 +- 0.13 | 7.71e+03 +- 6.2e+03 | 0.00235 +- 0.0011 |
| noise1 | 4 | 7.12 +- 0.61 | 6.18 +- 1.1 | 4.42 +- 1.6 | 4.29e+03 +- 3.6e+03 | 0.00731 +- 0.00062 |
| noise05 | 4 | 6.44 +- 0.57 | 7.64 +- 1.3 | 8.46 +- 4.6 | 1.64e+03 +- 8.3e+02 | 0.00334 +- 0.0021 |

