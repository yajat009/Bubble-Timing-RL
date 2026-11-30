# Bubbleformer rollout vs simulation, Twall 107

Frames 105-1999 (1895 frames, 189.5 time units). Rollout starts from simulation frames 100-104. Checkpoint: `Bubbleformer-S-PB-Subcooled.ckpt`.

| Statistic | Bubbleformer rollout | simulation Twall 107 | simulation, second half vs first half | simulation Twall 106 | simulation Twall 108 |
|---|---|---|---|---|---|
| departures | 173 | 228 | 124 | 217 | 242 |
| departures per 100 frames | 9.13 | 12 | 13.1 | 11.5 | 12.8 |
| mean interval (frames) | 10.9 | 8.21 | 7.41 | 8.7 | 7.81 |
| interval coefficient of variation | 0.883 | 0.817 | 0.803 | 0.742 | 0.843 |
| interval distance to simulation (frames) | 2.67 | 0 | 1.65 | 0.763 | 0.429 |
| heat-flux mean | 6.54e+04 | 6.06e+04 | 6.14e+04 | 5.99e+04 | 6.29e+04 |
| heat-flux std | 9.63e+03 | 7.64e+03 | 7.58e+03 | 6.84e+03 | 7.33e+03 |
| heat-flux histogram distance to simulation | 4.85e+03 | 0 | 1.59e+03 | 1.01e+03 | 2.31e+03 |
| heat-flux autocorrelation RMS difference to simulation | 0.32 | 0 | 0.0659 | 0.0416 | 0.0464 |
| heat flux around departures, RMS difference to simulation | 4.31e+03 | 0 | 1.56e+03 | 1.36e+03 | 1.88e+03 |
| vapor fraction | 0.0396 | 0.035 | 0.0369 | 0.0344 | 0.0411 |
