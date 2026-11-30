# Experiment 2: reward penalties for changed departure times

Mean penalty (reward of true - reward of changed), in noise-scale units, over 20 stretches of 1000 frames at Twall 98, 106. 0 = the reward does not see the change. Each reward term is capped at 10.

| Reward | shift | drop | duplicate | stretch | Pass (drop, duplicate, stretch > 2) |
|---|---|---|---|---|---|
| R2 | 0.00 | 0.00 | 0.00 | 0.00 | no (expected no: R2 has no timing term) |
| R3 | -0.03 | 6.27 | 5.63 | 6.87 | yes |
| R3d | -0.03 | 6.27 | 5.63 | 6.87 | yes |
| R4 | -0.03 | 6.27 | 5.63 | 6.87 | yes |
