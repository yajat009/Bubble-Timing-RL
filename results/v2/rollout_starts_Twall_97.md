# Bubbleformer rollouts from several start frames, Twall 97

Up to 1000 predicted frames per start. Checkpoint: `Bubbleformer-S-PB-Subcooled.ckpt`.

| Statistic | start 250: sim | start 250: rollout | start 500: sim | start 500: rollout | start 750: sim | start 750: rollout | start 995: sim | start 995: rollout |
|---|---|---|---|---|---|---|---|---|
| departures | 79 | 26 | 71 | 16 | 77 | 28 | 87 | 14 |
| departures per 100 frames | 7.9 | 2.6 | 7.1 | 1.6 | 7.7 | 2.8 | 8.7 | 1.4 |
| mean interval (frames) | 12.7 | 39.5 | 13.5 | 58.7 | 13.1 | 36.9 | 11.4 | 67.2 |
| interval CV | 0.722 | 1.07 | 0.738 | 1.09 | 0.841 | 0.771 | 0.903 | 1.18 |
| interval W1 to sim (frames) | - | 24.5 | - | 40.8 | - | 23.4 | - | 49.1 |
| heat flux mean | 4.61e+04 | 4.78e+04 | 4.58e+04 | 4.75e+04 | 4.63e+04 | 4.57e+04 | 4.71e+04 | 5.4e+04 |
| vapor fraction | 0.0258 | 0.0214 | 0.0268 | 0.0167 | 0.0275 | 0.0268 | 0.0277 | 0.0219 |
