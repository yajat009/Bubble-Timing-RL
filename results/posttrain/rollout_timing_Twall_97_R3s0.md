# Bubbleformer rollout vs simulation, Twall 97

Frames 105-1999 (1895 frames, 189.5 time units). Rollout starts from simulation frames 100-104. Checkpoint: `Bubbleformer-S-PB-Subcooled.ckpt`.

| Statistic | Bubbleformer rollout | simulation Twall 97 | simulation, second half vs first half | simulation Twall 96 | simulation Twall 98 |
|---|---|---|---|---|---|
| departures | 68 | 162 | 85 | 154 | 199 |
| departures per 100 frames | 3.59 | 8.55 | 8.97 | 8.13 | 10.5 |
| mean interval (frames) | 26.8 | 11.7 | 11.1 | 12.4 | 9.46 |
| interval coefficient of variation | 0.822 | 0.833 | 0.91 | 0.855 | 0.856 |
| interval distance to simulation (frames) | 14.8 | 0 | 1.98 | 0.98 | 2.16 |
| heat-flux mean | 6.41e+04 | 4.73e+04 | 4.72e+04 | 4.64e+04 | 4.97e+04 |
| heat-flux std | 1.62e+04 | 5.8e+03 | 5.75e+03 | 5.54e+03 | 6.21e+03 |
| heat-flux histogram distance to simulation | 1.68e+04 | 0 | 409 | 909 | 2.48e+03 |
| heat-flux autocorrelation RMS difference to simulation | 0.705 | 0 | 0.119 | 0.0693 | 0.113 |
| heat flux around departures, RMS difference to simulation | 1.53e+04 | 0 | 840 | 1.34e+03 | 2.13e+03 |
| vapor fraction | 0.0302 | 0.0263 | 0.0278 | 0.0258 | 0.0288 |
