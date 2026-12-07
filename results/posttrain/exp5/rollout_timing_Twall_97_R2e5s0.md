# Bubbleformer rollout vs simulation, Twall 97

Frames 105-1999 (1895 frames, 189.5 time units). Rollout starts from simulation frames 100-104. Checkpoint: `Bubbleformer-S-PB-Subcooled.ckpt`.

| Statistic | Bubbleformer rollout | simulation Twall 97 | simulation, second half vs first half | simulation Twall 96 | simulation Twall 98 |
|---|---|---|---|---|---|
| departures | 219 | 162 | 85 | 154 | 199 |
| departures per 100 frames | 11.6 | 8.55 | 8.97 | 8.13 | 10.5 |
| mean interval (frames) | 8.63 | 11.7 | 11.1 | 12.4 | 9.46 |
| interval coefficient of variation | 0.964 | 0.833 | 0.91 | 0.855 | 0.856 |
| interval distance to simulation (frames) | 3.03 | 0 | 1.98 | 0.98 | 2.16 |
| heat-flux mean | 7.06e+04 | 4.73e+04 | 4.72e+04 | 4.64e+04 | 4.97e+04 |
| heat-flux std | 9.21e+03 | 5.8e+03 | 5.75e+03 | 5.54e+03 | 6.21e+03 |
| heat-flux histogram distance to simulation | 2.33e+04 | 0 | 409 | 909 | 2.48e+03 |
| heat-flux autocorrelation RMS difference to simulation | 0.315 | 0 | 0.119 | 0.0693 | 0.113 |
| heat flux around departures, RMS difference to simulation | 2.41e+04 | 0 | 840 | 1.34e+03 | 2.13e+03 |
| vapor fraction | 0.0474 | 0.0263 | 0.0278 | 0.0258 | 0.0288 |
