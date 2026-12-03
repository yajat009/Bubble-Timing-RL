# Bubbleformer rollout vs simulation, Twall 85

Frames 105-1999 (1895 frames, 189.5 time units). Rollout starts from simulation frames 100-104. Checkpoint: `Bubbleformer-S-PB-Subcooled.ckpt`.

| Statistic | Bubbleformer rollout | simulation Twall 85 | simulation, second half vs first half | simulation Twall 86 | simulation Twall 88 |
|---|---|---|---|---|---|
| departures | 32 | 16 | 11 | 33 | 46 |
| departures per 100 frames | 1.69 | 0.844 | 1.16 | 1.74 | 2.43 |
| mean interval (frames) | 53.8 | 89.9 | 76.4 | 26.5 | 39.4 |
| interval coefficient of variation | 1.1 | 0.961 | 0.611 | 0.758 | 0.703 |
| interval distance to simulation (frames) | 31.7 | 0 | 28.1 | 56.6 | 43.9 |
| heat-flux mean | 7.44e+04 | 2.39e+04 | 2.64e+04 | 2.72e+04 | 3.14e+04 |
| heat-flux std | 5.85e+04 | 4.54e+03 | 4.19e+03 | 8.2e+03 | 5.68e+03 |
| heat-flux histogram distance to simulation | 5.05e+04 | 0 | 4.97e+03 | 3.68e+03 | 7.51e+03 |
| heat-flux autocorrelation RMS difference to simulation | 0.402 | 0 | 0.368 | 0.199 | 0.196 |
| heat flux around departures, RMS difference to simulation | 3.26e+04 | 0 | 3.14e+03 | 8.68e+03 | 6.28e+03 |
| vapor fraction | 0.0319 | 0.0134 | 0.013 | 0.0162 | 0.0161 |
