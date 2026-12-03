# Bubbleformer rollout vs simulation, Twall 117

Frames 105-1999 (1895 frames, 189.5 time units). Rollout starts from simulation frames 100-104. Checkpoint: `Bubbleformer-S-PB-Subcooled.ckpt`.

| Statistic | Bubbleformer rollout | simulation Twall 117 | simulation, second half vs first half | simulation Twall 114 | simulation Twall 116 |
|---|---|---|---|---|---|
| departures | 117 | 262 | 135 | 256 | 267 |
| departures per 100 frames | 6.17 | 13.8 | 14.2 | 13.5 | 14.1 |
| mean interval (frames) | 16.2 | 7.25 | 6.99 | 7.39 | 7.05 |
| interval coefficient of variation | 0.838 | 0.879 | 0.877 | 0.793 | 0.792 |
| interval distance to simulation (frames) | 8.81 | 0 | 0.818 | 0.532 | 0.429 |
| heat-flux mean | 9.7e+04 | 7.08e+04 | 7.02e+04 | 6.85e+04 | 6.99e+04 |
| heat-flux std | 2.91e+04 | 8.71e+03 | 7.97e+03 | 8.28e+03 | 8.63e+03 |
| heat-flux histogram distance to simulation | 2.62e+04 | 0 | 1.33e+03 | 2.32e+03 | 859 |
| heat-flux autocorrelation RMS difference to simulation | 0.83 | 0 | 0.0766 | 0.0381 | 0.0628 |
| heat flux around departures, RMS difference to simulation | 1.58e+04 | 0 | 1.72e+03 | 2.48e+03 | 1.1e+03 |
| vapor fraction | 0.0441 | 0.0495 | 0.05 | 0.0419 | 0.0468 |
